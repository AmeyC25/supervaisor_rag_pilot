import json
import logging
import os
import time
from collections import deque, OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple, Set, Sequence
import copy

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from .llm import llm_generate
from .cache import SemanticCache
from .config import (
    MODEL_EMBED,
    MODEL_AUDIO,
    TOPK_RETRIEVE,
    PIPELINE_LOG_LEVEL,
    MODEL_ROUTER,
    QWEN_CHITCHAT_TIMEOUT,
    ROUTER_TIMEOUT,
    HISTORY_QUEUE_LENGTH,
)
from .index import EnhancedVectorIndex
# LLM functions - direct OpenAI calls are used in handle_simple_parallel
from .local_embeddings import embed_text
from .memory import Memory
from .providers import openai_client, run_ollama_chat
from .tools import tool_executor, tool_registry
from .utils import cosine
from .recommendation_system import ProductRecommendationSystem
from .canvas_agent import generate_canvas_spec
from telemetry.event_logger import event_logger
from .pipeline_constants import (
    ACKNOWLEDGEMENT_PHRASES,
    ACKNOWLEDGEMENT_TOKENS,
    ALNUM_APOS_RE,
    ALNUM_RE,
    DIRECT_MATCH_HIGH_SCORE,
    GENERIC_DIRECT_REQUEST_FILLERS,
    GENERIC_PRODUCT_TOKENS,
    NON_INFORMATIVE_TOKENS,
    PRODUCTS_FILE,
)
# Unified classifier no longer used in simple parallel architecture


rec_system = ProductRecommendationSystem(
    "not-set",  # Won't error if not set
    PRODUCTS_FILE
)
tool_registry.add_tool_dependencies({"rec_system": rec_system, "TOPK_RETRIEVE": TOPK_RETRIEVE})


logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | pipeline | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
logger.setLevel(PIPELINE_LOG_LEVEL)
class EnhancedPipeline:
    """End-to-end retrieval augmented generation pipeline for RAG chat."""

    def __init__(self, index: EnhancedVectorIndex, cache: SemanticCache, memory: Memory):
        self.index = index
        self.cache = cache
        self.memory = memory
        self.hybrid_session_id: Optional[str] = None
        self._fallback_session_id = f"pipeline-{id(self)}"
        self.history_queue_length = max(1, int(HISTORY_QUEUE_LENGTH))
        self.recent_rag_results: deque = deque(maxlen=self.history_queue_length)
        self.rag_query_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._embedding_cache: Dict[str, np.ndarray] = {}
        # Load store_json once
        try:
            with open(os.path.join(os.path.dirname(__file__), "..", "product.json"), "r", encoding="utf-8") as f:
                self.store_json = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.store_json = {}
        self.placement_index = self._build_placement_index()

    def set_hybrid_session(self, session_id: Optional[str]) -> None:
        """Assign the API session id used by the Hybrid RAG adapter."""
        self.hybrid_session_id = session_id

    def _session_key(self, candidate: Optional[str]) -> str:
        """Resolve the session identifier used for telemetry."""
        if candidate:
            return candidate
        if self.hybrid_session_id:
            return self.hybrid_session_id
        return self._fallback_session_id

    def _log_stage(
        self,
        session_id: Optional[str],
        stage: str,
        detail: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a structured pipeline stage event."""
        sid = self._session_key(session_id)
        event_logger.log_pipeline_stage(sid, stage, detail, payload)

    def _normalize_category_key(self, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        lower = value.strip().lower()
        replacements = {
            "hair care": "haircare",
            "hair-care": "haircare",
            "beauty tools": "beauty_tools",
            "beauty-tools": "beauty_tools",
        }
        normalized = replacements.get(lower)
        if normalized:
            return normalized
        return lower.replace(" ", "_")

    @staticmethod
    def _score_to_confidence(score: float) -> float:
        if score <= 0:
            return 0.0
        return min(1.0, score / DIRECT_MATCH_HIGH_SCORE)

    @staticmethod
    def _recommendation_key(product: Dict[str, Any]) -> Optional[str]:
        sku = str(
            product.get("sku")
            or product.get("SKU")
            or product.get("product_id")
            or product.get("id")
            or ""
        ).strip()
        if sku:
            return sku.lower()
        title = str(product.get("title") or product.get("name") or "").strip().lower()
        brand = str(product.get("brand") or "").strip().lower()
        if title or brand:
            return f"{brand}::{title}"
        try:
            return json.dumps(product, sort_keys=True)
        except Exception:
            return str(id(product))

    def _resolve_direct_product(
        self,
        signals: Dict[str, Any],
        user_query: str,
        category_hint: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        queries: List[str] = []
        sku_hint = signals.get("sku")
        title_hint = str(signals.get("title") or "").strip()
        brand_hint = str(signals.get("brand") or "").strip()
        if sku_hint:
            queries.append(str(sku_hint))
        if title_hint and brand_hint:
            queries.append(f"{brand_hint} {title_hint}")
        if title_hint:
            queries.append(title_hint)
        if brand_hint and not title_hint:
            queries.append(brand_hint)
        queries.append(user_query)

        normalized_sku = str(sku_hint or "").strip().lower()
        seen_queries: Set[str] = set()

        for raw_query in queries:
            query = (raw_query or "").strip()
            if not query:
                continue
            key = query.lower()
            if key in seen_queries:
                continue
            seen_queries.add(key)

            for candidate in self._lookup_product_via_tool(query, category_hint, num_results=5):
                candidate_sku = str(candidate.get("sku") or candidate.get("id") or "").strip().lower()
                candidate_title = str(candidate.get("title") or candidate.get("name") or "").strip().lower()
                candidate_brand = str(candidate.get("brand") or "").strip().lower()

                if normalized_sku and candidate_sku == normalized_sku:
                    return candidate
                if title_hint and title_hint.lower() in candidate_title:
                    if not brand_hint or not candidate_brand or brand_hint.lower() in candidate_brand:
                        return candidate
                if brand_hint and not title_hint and brand_hint.lower() in candidate_brand:
                    return candidate
                if not normalized_sku and not title_hint and not brand_hint:
                    return candidate
        return None

    def _apply_direct_product_selection(
        self,
        product: Dict[str, Any],
        category_hint: Optional[str],
        confidence: float,
        metrics: Dict[str, Any],
        current_category: Optional[str],
        require_confirmation: bool = False,
        source: str = "controller",
    ) -> Tuple[Optional[str], float]:
        resolved_category = self._category_for_memory(product.get("category")) or self._category_for_memory(category_hint)
        confidence = max(0.0, min(1.0, confidence))
        score = confidence * DIRECT_MATCH_HIGH_SCORE

        if require_confirmation or confidence < 0.75:
            metrics["candidate_product_info"] = product
            metrics["candidate_product_score"] = score
            metrics["candidate_product_category"] = resolved_category
        else:
            if resolved_category and resolved_category != "general":
                metrics["direct_product_category"] = resolved_category
                current_category = resolved_category
            if resolved_category:
                metrics["recent_category"] = resolved_category
            metrics["direct_product_confidence"] = confidence
            if resolved_category and resolved_category != "general":
                self.memory.set_last_product(
                    resolved_category,
                    product,
                    confidence=self._score_to_confidence(score),
                    source=source,
                )
        return current_category, max(confidence, metrics.get("controller_category_confidence") or 0.0)

    def _looks_like_direct_product_request(self, user_q: str) -> bool:
        if not user_q:
            return False
        lowered = user_q.lower()
        triggers = [
            "do you have",
            "have you got",
            "looking for",
            "searching for",
            "trying to find",
            "want",
            "need",
            "show me",
            "get me",
            "find me",
        ]
        if not any(trigger in lowered for trigger in triggers):
            return False
        tokens = [tok for tok in ALNUM_RE.findall(lowered) if tok not in NON_INFORMATIVE_TOKENS]
        if len(tokens) < 2:
            return False
        informative_tokens = [
            tok
            for tok in tokens
            if tok not in GENERIC_PRODUCT_TOKENS and tok not in GENERIC_DIRECT_REQUEST_FILLERS
        ]
        return bool(informative_tokens)

    def _is_detail_followup_query(self, user_q: str) -> bool:
        if not user_q:
            return False
        lowered = user_q.strip().lower()
        if not lowered:
            return False
        detail_keywords = [
            "price",
            "cost",
            "how much",
            "discount",
            "sale",
            "deal",
            "rating",
            "ratings",
            "review",
            "reviews",
            "ingredient",
            "ingredients",
            "benefit",
            "benefits",
            "usage",
            "use it",
            "apply it",
            "how to apply",
            "how to use",
            "size",
            "ml",
            "oz",
            "available",
            "stock",
            "shade",
            "color options",
        ]
        return any(keyword in lowered for keyword in detail_keywords)

    def _is_acknowledgement(self, user_q: str) -> bool:
        if not user_q:
            return False
        lowered = user_q.strip().lower()
        if not lowered:
            return False
        if lowered in ACKNOWLEDGEMENT_PHRASES:
            return True
        tokens = ALNUM_APOS_RE.findall(lowered)
        if not tokens:
            return False
        for tok in tokens:
            if tok not in ACKNOWLEDGEMENT_TOKENS:
                return False
        return True

    def _ensure_recommendation_coverage(
        self,
        base: Sequence[Dict[str, Any]],
        user_query: str,
        category: Optional[str],
        minimum: int,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        seen: Set[str] = set()

        def add_items(items: Sequence[Dict[str, Any]]) -> None:
            for item in items:
                if not isinstance(item, dict):
                    continue
                key = self._recommendation_key(item)
                if key is None:
                    continue
                title_text = str(item.get("title") or item.get("name") or "").strip()
                brand_text = str(item.get("brand") or "").strip()
                if not title_text and not brand_text:
                    continue
                if key in seen:
                    continue
                seen.add(key)
                results.append(item if item in base else dict(item))

        add_items(base)
        if len(results) >= minimum:
            return results

        if rec_system is None:
            return results

        normalized_category = self._category_for_memory(category)
        fetch_targets: List[Optional[str]] = [normalized_category]
        if normalized_category and normalized_category != "general":
            fetch_targets.append(None)

        request_size = max(minimum * 2, minimum + 3)
        for target in fetch_targets:
            try:
                extra = rec_system.get_recommendations(
                    user_query=user_query,
                    num_recommendations=request_size,
                    fast_mode=True,
                    category=target,
                )
            except Exception as exc:
                logger.debug("recommendation expansion failed category=%s error=%s", target, exc)
                continue
            add_items(extra.get("recommendations") or [])
            if len(results) >= minimum:
                break

        return results

    @staticmethod
    def _default_section_for_category(category: Optional[str]) -> Optional[str]:
        mapping = {
            "haircare": "F1-HAIRCARE",
            "skincare": "F1-SKINCARE",
            "makeup": "F1-MAKEUP",
            "fragrance": "F1-FRAGRANCE",
        }
        return mapping.get((category or "").lower())

    def _enforce_display_canvas(
        self,
        canvas_spec: Optional[Dict[str, Any]],
        recommendations: List[Dict[str, Any]],
        category: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        if not recommendations:
            return canvas_spec

        highlighted: List[Dict[str, Any]] = []
        seen_highlight: Set[str] = set()
        for rec in recommendations:
            sku_raw = rec.get("sku") or rec.get("SKU") or rec.get("product_id")
            if sku_raw:
                sku_str = str(sku_raw)
            else:
                key = self._recommendation_key(rec)
                sku_str = key if key else f"item-{len(highlighted) + 1}"
            if sku_str in seen_highlight:
                continue
            seen_highlight.add(sku_str)
            item = {"sku": sku_str}
            placement = self.placement_index.get(sku_str)
            if placement:
                item["position"] = placement.get("position")
                item["label"] = placement.get("position_label")
            highlighted.append(item)
            if len(highlighted) >= 5:
                break

        fallback_props: Dict[str, Any] = {
            "section_id": self._default_section_for_category(category) or "F1-SKINCARE",
            "highlighted": highlighted[:5],
        }

        if not isinstance(canvas_spec, dict):
            return {"component": "Display", "props": fallback_props}

        component = canvas_spec.get("component")
        props = canvas_spec.setdefault("props", {})
        if not isinstance(props, dict):
            props = {}
            canvas_spec["props"] = props

        existing_highlighted = props.get("highlighted")
        if (
            component != "Display"
            or not isinstance(existing_highlighted, list)
            or len(existing_highlighted) < min(len(highlighted), 5)
        ):
            return {"component": "Display", "props": fallback_props}

        if "section_id" not in props or not props["section_id"]:
            props["section_id"] = fallback_props["section_id"]

        return canvas_spec

    def _controller_conversation_summary(self, limit: int = 6) -> str:
        history = self.memory.conversation_history[-limit:]
        if not history:
            return "No prior conversation."
        lines: List[str] = []
        for turn in reversed(history):
            role = turn.get("role", "")
            text = turn.get("text", "")
            lines.append(f"{role}: {text}")
        return "\n".join(lines)

    def _controller_preference_snapshot(self) -> Dict[str, Dict[str, str]]:
        snapshot: Dict[str, Dict[str, str]] = {}
        for cat, state in self.memory.by_cat.items():
            if getattr(state, "preferences", None):
                snapshot[cat] = dict(state.preferences)
        return snapshot

    def _controller_recent_product_titles(self, limit: int = 4) -> List[str]:
        titles: List[str] = []
        for state in self.memory.by_cat.items():
            cat, cat_state = state
            for entry in getattr(cat_state, "recent_products", []):
                title = (
                    entry.product.get("title")
                    or entry.product.get("name")
                    or entry.product.get("sku")
                )
                if title and title not in titles:
                    titles.append(title)
                if len(titles) >= limit:
                    break
            if len(titles) >= limit:
                break
        return titles

    def _build_placement_index(self) -> Dict[str, Dict[str, Any]]:
        index: Dict[str, Dict[str, Any]] = {}
        placements = (self.store_json or {}).get("placements", [])
        for placement in placements:
            section_id = placement.get("section_id")
            for cell in placement.get("grid", []):
                sku = str(cell.get("sku") or "").strip()
                if not sku:
                    continue
                index[sku] = {
                    "section_id": section_id,
                    "position": cell.get("position"),
                    "position_label": cell.get("position_label") or cell.get("position"),
                }
        return index

    def _lookup_product_via_tool(
        self,
        query: str,
        category_hint: Optional[str] = None,
        num_results: int = 5,
    ) -> List[Dict[str, Any]]:
        if not query or rec_system is None:
            return []
        try:
            response = rec_system.get_recommendations(
                user_query=query,
                num_recommendations=max(1, num_results),
                fast_mode=True,
                category=category_hint,
            )
        except Exception as exc:
            logger.debug("direct_product: tool lookup failed query=%s error=%s", query, exc)
            return []
        recs = response.get("recommendations") or []
        return [rec for rec in recs if isinstance(rec, dict)]

    def _resolve_direct_product(
        self,
        signals: Dict[str, Any],
        user_query: str,
        category_hint: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        queries: List[str] = []
        sku_hint = signals.get("sku")
        title_hint = str(signals.get("title") or "").strip()
        brand_hint = str(signals.get("brand") or "").strip()
        if sku_hint:
            queries.append(str(sku_hint))
        if title_hint and brand_hint:
            queries.append(f"{brand_hint} {title_hint}")
        if title_hint:
            queries.append(title_hint)
        if brand_hint and not title_hint:
            queries.append(brand_hint)
        queries.append(user_query)

        seen_queries: Set[str] = set()
        normalized_sku = str(sku_hint or "").strip().lower()
        for raw_query in queries:
            query = (raw_query or "").strip()
            if not query:
                continue
            key = query.lower()
            if key in seen_queries:
                continue
            seen_queries.add(key)

            for candidate in self._lookup_product_via_tool(query, category_hint, num_results=5):
                candidate_sku = str(candidate.get("sku") or candidate.get("id") or "").strip().lower()
                candidate_title = str(candidate.get("title") or candidate.get("name") or "").strip().lower()
                candidate_brand = str(candidate.get("brand") or "").strip().lower()

                if normalized_sku and candidate_sku == normalized_sku:
                    return candidate
                if title_hint and title_hint.lower() in candidate_title:
                    if not brand_hint or not candidate_brand or brand_hint.lower() in candidate_brand:
                        return candidate
                if brand_hint and not title_hint and brand_hint.lower() in candidate_brand:
                    return candidate
                if not normalized_sku and not title_hint and not brand_hint:
                    return candidate
        return None

    def _rank_products_by_name_similarity(
        self,
        user_q: str,
        products: List[Dict[str, Any]],
        metrics: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Order products by semantic similarity between the query and product naming."""

        if not products:
            return []
        if len(products) == 1:
            return list(products)

        query_text = user_q.strip()
        if not query_text:
            return list(products)

        query_emb = self._get_text_embedding(query_text)
        if query_emb is None:
            return list(products)

        def build_candidate_text(product: Dict[str, Any]) -> str:
            parts: List[str] = []
            for key in ("brand", "title", "name", "product_type"):
                value = product.get(key)
                if value:
                    parts.append(str(value))
            if not parts:
                sku = (
                    product.get("sku")
                    or product.get("product_id")
                    or product.get("id")
                    or product.get("SKU")
                )
                if sku:
                    parts.append(str(sku))
            return " ".join(parts).strip()

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for product in products:
            candidate_text = build_candidate_text(product)
            if not candidate_text:
                continue
            candidate_emb = self._get_text_embedding(candidate_text)
            if candidate_emb is None:
                continue
            similarity = cosine(query_emb, candidate_emb)
            scored.append((similarity, product))

        if not scored:
            return list(products)

        scored.sort(key=lambda item: item[0], reverse=True)
        ranked: List[Dict[str, Any]] = [product for _, product in scored]
        seen_ids = {id(product) for product in ranked}

        for product in products:
            if id(product) not in seen_ids:
                ranked.append(product)
                seen_ids.add(id(product))

        if metrics is not None and scored:
            top_similarity = float(scored[0][0])
            metrics["top_name_similarity"] = top_similarity
            top_product = ranked[0]
            metrics["top_name_similarity_title"] = (
                top_product.get("title")
                or top_product.get("name")
                or top_product.get("sku")
            )

        return ranked

    def _category_for_memory(self, category: Optional[str]) -> str:
        normalized = self._normalize_category_key(category)
        return normalized if normalized else "general"

    def _filter_seen_recommendations(
        self,
        recommendations: List[Dict[str, Any]],
        category: Optional[str],
        *,
        preserve_first: bool = False,
    ) -> List[Dict[str, Any]]:
        if not recommendations:
            return recommendations

        cat_key = self._category_for_memory(category)
        if cat_key == "general":
            return recommendations

        seen_skus = self.memory.get_seen_skus(cat_key)
        if not seen_skus:
            return recommendations

        filtered: List[Dict[str, Any]] = []
        seen_set = set(seen_skus)

        for rec in recommendations:
            sku = (
                rec.get("sku")
                or rec.get("SKU")
                or rec.get("product_id")
                or rec.get("id")
            )
            key = str(sku).strip().lower() if sku else None
            if key and key in seen_set:
                continue
            filtered.append(rec)

        if filtered:
            return filtered

        if not preserve_first:
            return recommendations

        # allow at least first unseen if everything filtered; pick next after removing duplicates
        unique: List[Dict[str, Any]] = []
        seen_keys: Set[str] = set()
        for rec in recommendations:
            key = str(
                rec.get("sku")
                or rec.get("SKU")
                or rec.get("product_id")
                or rec.get("id")
                or ""
            ).strip().lower()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique.append(rec)
        return unique

    def _get_text_embedding(self, text: str) -> Optional[np.ndarray]:
        if not text:
            return None
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached

        vec = embed_text(text)
        if vec is None and openai_client is not None:
            try:
                res = openai_client.embeddings.create(input=[text], model=MODEL_EMBED)
                vec = res.data[0].embedding
            except Exception:
                vec = None

        if vec is None:
            return None
        arr = np.array(vec, dtype=np.float32)
        self._embedding_cache[text] = arr
        return arr

    def _format_price(self, price: Any) -> Optional[str]:
        try:
            value = float(price)
            if value <= 0:
                return None
            text = f"${value:,.2f}"
            if text.endswith(".00"):
                text = text[:-3]
            return text
        except (TypeError, ValueError):
            if isinstance(price, str):
                stripped = price.strip()
                return stripped or None
        return None

    def _build_offline_answer(
        self,
        category: Optional[str],
        user_q: str,
        recommendations: List[Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> str:
        if not recommendations:
            if user_q.strip():
                return (
                    "Thanks for the details! I could not match anything yet, "
                    "but you can tweak the description or ask about another item."
                )
            return "Let me know what you have in mind and I'll try to find a match."

        friendly_category = (category or "products").replace("_", " ")
        pref_summary = metrics.get("preference_summary")
        if pref_summary:
            intro = f"Here are some {friendly_category} picks that match {pref_summary}:"
        else:
            intro = f"Here are a few {friendly_category} options that might fit:"

        lines = [intro]
        for rec in recommendations[:3]:

            title = rec.get("title") or rec.get("name") or rec.get("sku") or "Product"
            brand = rec.get("brand")
            label = title
            if brand and brand.lower() not in title.lower():
                label = f"{brand} {title}"

            detail_parts: List[str] = []
            price_text = self._format_price(rec.get("price"))
            if price_text:
                detail_parts.append(price_text)

            benefits = rec.get("benefits")
            if isinstance(benefits, list) and benefits:
                detail_parts.append(benefits[0])

            rating = rec.get("rating")
            try:
                if rating:
                    r_value = float(rating)
                    if r_value > 0:
                        detail_parts.append(f"Rated {r_value:.1f}/5")
            except (TypeError, ValueError):
                pass

            if detail_parts:
                lines.append(f"- {label}: {', '.join(detail_parts)}")
            else:
                lines.append(f"- {label}")

        return "\n".join(lines)

    def _route_chitchat_or_tool_params(
        self,
        user_q: str,
        rag_history: List[Dict[str, Any]],
        user_query_history: List[str],
        request_id: str,
    ) -> Tuple[bool, Dict[str, Any], float, str]:
        """
        Single-call router: detect chit-chat or return tool parameters.
        Returns (is_chitchat, tool_params, elapsed_ms, raw_label).
        """
        start = time.perf_counter()
        cleaned = (user_q or "").strip()
        if not cleaned:
            return False, {"query": []}, 0.0, "empty"

        history_snippet = ""
        if rag_history:
            try:
                history_snippet = json.dumps(rag_history[-self.history_queue_length :], ensure_ascii=False)
            except Exception:
                history_snippet = ""

        user_query_snippet = ""
        if user_query_history:
            try:
                limit = max(len(self.recent_rag_results), self.history_queue_length)
                user_query_snippet = json.dumps(user_query_history[-limit:], ensure_ascii=False)
            except Exception:
                user_query_snippet = ""

        system = (
            "You route a beauty shopping assistant. "
            "If the message is pure chit-chat/greeting/smalltalk and does NOT need product help, respond EXACTLY with the single word 'Chitchat'. "
            "Otherwise respond ONLY with JSON containing the parameters for the `product_knowledge_base_retriever` tool. "
            "JSON keys: `query` (string or array of strings for each product/item to search). "
            "Use RECENT_USER_QUERIES and RAG_HISTORY to resolve pronouns or references like 'both', 'compare them', or 'the first one', and include multiple queries when appropriate. No extra text."
            "if user asks for show me similar products to 'X', X could be in RAG_HISTORY or RECENT_USER_QUERIES, extract it then use it's features as input to product_knowledge_base_retriever as query, if not found, just use the product name 'X' as query."
        )
        user_content = f"QUESTION: {cleaned}"
        if history_snippet:
            user_content += f"\nRAG_HISTORY: {history_snippet}"
        if user_query_snippet:
            user_content += f"\nRECENT_USER_QUERIES: {user_query_snippet}"

        raw = run_ollama_chat(
            MODEL_ROUTER,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            num_predict=160,
            timeout=max(ROUTER_TIMEOUT, QWEN_CHITCHAT_TIMEOUT),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        if not raw:
            return False, {"query": [cleaned]}, elapsed_ms, "empty_response"

        normalized = raw.strip()
        if normalized.lower().startswith("chitchat"):
            return True, {}, elapsed_ms, normalized

        parsed: Dict[str, Any] = {}
        try:
            parsed = json.loads(normalized)
        except Exception:
            parsed = {}

        if isinstance(parsed, dict):
            params: Dict[str, Any] = {}
            query_val = parsed.get("query") or parsed.get("queries") or parsed.get("search_query")
            # category_hint = parsed.get("category_hint") or parsed.get("category")

            queries: List[str] = []
            if isinstance(query_val, str):
                queries = [query_val]
            elif isinstance(query_val, (list, tuple)):
                queries = [str(q).strip() for q in query_val if str(q).strip()]

            if not queries:
                queries = [cleaned]

            params["query"] = queries
            # if category_hint:
            #     params["category_hint"] = str(category_hint).strip()

            return False, params, elapsed_ms, normalized

        return False, {"query": [cleaned]}, elapsed_ms, normalized

    def _record_rag_snapshot(
        self,
        queries: List[str],
        recommendations: List[Dict[str, Any]],
        category_hint: Optional[str],
    ) -> None:
        slim_recs = self._slim_recommendations_for_history(recommendations)
        if not slim_recs:
            return
        payload = {
            "queries": queries,
            "category": self._category_for_memory(category_hint) or "general",
            "recommendations": slim_recs,
            "timestamp": time.time(),
        }
        self.recent_rag_results.append(payload)

    def _rag_cache_key(self, queries: Sequence[str], category_hint: Optional[str]) -> Optional[str]:
        if not queries:
            return None
        normalized_queries = [str(q).strip() for q in queries if str(q).strip()]
        if not normalized_queries:
            return None
        payload = {"queries": normalized_queries, "category_hint": category_hint or ""}
        try:
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)
        except Exception:
            return "|".join(normalized_queries)

    def _get_cached_rag_result(self, cache_key: Optional[str]) -> Optional[Dict[str, Any]]:
        if not cache_key:
            return None
        entry = self.rag_query_cache.get(cache_key)
        if not entry:
            return None
        self.rag_query_cache.move_to_end(cache_key)
        try:
            recs = copy.deepcopy(entry.get("recommendations") or [])
            per_query_results = copy.deepcopy(entry.get("per_query_results") or [])
        except Exception:
            recs = entry.get("recommendations") or []
            per_query_results = entry.get("per_query_results") or []
        return {"recommendations": recs, "per_query_results": per_query_results}

    def _set_cached_rag_result(
        self,
        cache_key: Optional[str],
        recommendations: List[Dict[str, Any]],
        per_query_results: List[Dict[str, Any]],
    ) -> None:
        if not cache_key or not recommendations:
            return
        try:
            recs = copy.deepcopy(recommendations)
            per_query = copy.deepcopy(per_query_results)
        except Exception:
            recs = list(recommendations)
            per_query = list(per_query_results)
        self.rag_query_cache[cache_key] = {
            "recommendations": recs,
            "per_query_results": per_query,
        }
        self.rag_query_cache.move_to_end(cache_key)
        while len(self.rag_query_cache) > self.history_queue_length:
            self.rag_query_cache.popitem(last=False)

    @staticmethod
    def _slim_recommendations_for_history(
        recommendations: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Trim recommendation payloads before storing in rag history to avoid
        retaining large product blobs.
        """
        slimmed: List[Dict[str, Any]] = []
        for rec in recommendations:
            if not isinstance(rec, dict):
                continue
            features = rec.get("features") or []
            if isinstance(features, str):
                features = [features]
            slimmed.append(
                {
                    "title": rec.get("title") or rec.get("name"),
                    "sku": rec.get("sku") or rec.get("id") or rec.get("product_id"),
                    "features": features,
                }
            )
        return slimmed

    def _rag_history_for_prompt(self) -> List[Dict[str, Any]]:
        history: List[Dict[str, Any]] = []
        for entry in list(self.recent_rag_results):
            recs = []
            for prod in entry.get("recommendations", [])[:3]:
                if not isinstance(prod, dict):
                    continue
                features = prod.get("features") or []
                recs.append({
                    "sku": prod.get("sku"),
                    "title": prod.get("title") or prod.get("name"),
                    "features": features,
                })
            history.append({
                "queries": entry.get("queries", []),
                "category": entry.get("category"),
                "top_matches": recs,
            })
        return history

    def _recent_user_queries(self, limit: Optional[int] = None) -> List[str]:
        """Return the most recent user queries (oldest -> newest) up to limit."""
        if limit is None:
            limit = self.history_queue_length
        queries: List[str] = []
        for turn in reversed(self.memory.conversation_history):
            if turn.get("role") != "user":
                continue
            text = (turn.get("text") or "").strip()
            if not text:
                continue
            queries.append(text)
            if len(queries) >= limit:
                break
        return list(reversed(queries))

    def _recent_conversation(self, max_turns: Optional[int] = None, truncate: int = 160) -> str:
        """Format recent user/assistant turns for prompting (latest first)."""
        if max_turns is None:
            max_turns = self.history_queue_length
        lines: List[str] = []
        for turn in reversed(self.memory.conversation_history[-max_turns:]):
            role = turn.get("role")
            if role not in {"user", "assistant"}:
                continue
            text = (turn.get("text") or "").strip()
            if truncate and len(text) > truncate:
                text = text[:truncate] + "..."
            lines.append(f"{role}: {text}")
        return "\n".join(lines)

    def _recent_recommendations_fallback(self, limit: int = 10) -> List[Dict[str, Any]]:
        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for entry in reversed(self.recent_rag_results):
            for prod in entry.get("recommendations", []):
                if not isinstance(prod, dict):
                    continue
                sku = str(prod.get("sku") or prod.get("id") or prod.get("product_id") or "").strip().lower()
                title_key = str(prod.get("title") or prod.get("name") or "").strip().lower()
                feature_key = "::".join((prod.get("features") or [])[:2]) if isinstance(prod.get("features"), list) else ""
                key = sku or f"{title_key}::{feature_key}"
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(prod)
                if len(deduped) >= limit:
                    return deduped
        return deduped

    def handle(
        self, 
        user_q: str, 
        stream_callback: Optional[Callable[[str], None]] = None,
        clarification_context: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Main pipeline handler using Simple Parallel Architecture.
        
        Flow:
        1. Direct RAG tool execution (no pre-classification)
        2. Single LLM call with product context
        3. Canvas generation in parallel

        Args:
            user_q: User query text
            stream_callback: Optional callback for streaming responses
            clarification_context: Unused (kept for backward compatibility)
                
        Returns:
            Dict with answer, recommendations, canvas_spec, timings, etc.
        """
        return self.handle_simple_parallel(user_q, stream_callback, clarification_context, session_id=session_id)
    
    def handle_simple_parallel(
        self,
        user_q: str,
        stream_callback: Optional[Callable[[str], None]] = None,
        clarification_context: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        SIMPLE PARALLEL ARCHITECTURE (Qwen-driven routing, no LLM tool calls)

        Flow:
        1. Single Qwen (Ollama) call routes chit-chat vs tool params for product_knowledge_base_retriever
        2. If tools needed, execute single RAG tool call
        3. Final response via MODEL_AUDIO (OpenAI) using retrieved products; canvas uses latest RAG + history
        """
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()
        request_id = f"req-{int(t_start * 1000)}"
        session_key = self._session_key(session_id)

        logger.info("req_id=%s event=simple_parallel_start query=%r", request_id, user_q)
        self._log_stage(
            session_key,
            "pipeline_entry",
            "simple_parallel_start",
            {"request_id": request_id, "query": user_q},
        )

        base_category = self.memory.get_last_user_category() or "general"
        self.memory.append_user(base_category, user_q, None)
        rag_history_context = self._rag_history_for_prompt()
        user_query_history = self._recent_user_queries(limit=self.history_queue_length)
        recent_conversation = self._recent_conversation(max_turns=self.history_queue_length)

        # Combined routing: chit-chat OR tool parameters
        is_chitchat, tool_params, router_ms, router_label = self._route_chitchat_or_tool_params(
            user_q, rag_history_context, user_query_history, request_id
        )
        timings["router_ms"] = router_ms
        logger.info(
            "req_id=%s event=combined_router is_chitchat=%r router_label=%r",
            request_id,
            is_chitchat,
            router_label,
        )
        logger.debug("req_id=%s router_latency_ms=%.1f label=%s", request_id, router_ms, router_label)
        self._log_stage(
            session_key,
            "intent_router",
            "combined_router",
            {
                "request_id": request_id,
                "is_chitchat": is_chitchat,
                "router_label": router_label,
                "tool_params": tool_params,
            },
        )
        if is_chitchat:
            system = (
                "You are 'Sam', an in-store beauty voice assistant. Stay warm and concise (1-2 short sentences), keep chit-chat brief, and gently steer back to beauty shopping. "
                "If appropriate, politely ask if they'd like help finding a product or recommendation. Remain professional and avoid broad small talk."
            )
            answer_tokens: List[str] = []
            chitchat_prompt = user_q
            if recent_conversation:
                chitchat_prompt = f"{user_q}\n\nRecent conversation (latest first):\n{recent_conversation}"

            def emit(evt: Any) -> None:
                if isinstance(evt, str):
                    answer_tokens.append(evt)
                if stream_callback:
                    stream_callback(evt)

            llm_start = time.perf_counter()
            answer, total_latency, first_latency = llm_generate(
                MODEL_AUDIO,
                system,
                chitchat_prompt,
                max_tokens=120,
                is_main_llm=False,
                stream_callback=emit,
                request_id=request_id,
            )
            timings["llm_first_token_ms"] = (first_latency or 0.0) * 1000
            timings["llm_total_ms"] = (total_latency or 0.0) * 1000
            timings["first_token_overall_ms"] = ((llm_start - t_start) + (first_latency or 0.0)) * 1000
            timings["e2e_ms"] = (time.perf_counter() - t_start) * 1000

            self.memory.append_assistant(base_category, answer)
            self._log_stage(
                session_key,
                "llm_response",
                "chitchat_reply",
                {
                    "request_id": request_id,
                    "answer": answer,
                    "first_token_ms": timings["llm_first_token_ms"],
                    "total_ms": timings["llm_total_ms"],
                },
            )
            self._log_stage(
                session_key,
                "pipeline_complete",
                "simple_parallel_chitchat",
                {"request_id": request_id, "timings_ms": timings},
            )
            return {
                "category": base_category,
                "intent": "chitchat",
                "cached": False,
                "answer": answer,
                "spoken_response": answer,
                "recommendations": [],
                "timings_ms": timings,
                "context_inherited": False,
                "recent_category": base_category,
                "nlp_metrics": {"method": "simple_parallel_chitchat", "router_label": router_label},
                "tools_used": [],
                "tool_results": [],
                "answer_stream": answer_tokens or [answer],
                "canvas_spec": None,
                "architecture": "simple_parallel",
            }

        # Step 1: derive tool payload from router output
        raw_query_val = tool_params.get("query") if isinstance(tool_params, dict) else None
        category_hint = None
        if isinstance(tool_params, dict):
            category_hint = tool_params.get("category_hint")
            if raw_query_val is None:
                raw_query_val = tool_params.get("queries")

        queries_for_tool: List[str] = []
        if isinstance(raw_query_val, str) and raw_query_val.strip():
            queries_for_tool = [raw_query_val.strip()]
        elif isinstance(raw_query_val, (list, tuple)):
            queries_for_tool = [str(q).strip() for q in raw_query_val if str(q).strip()]

        if not queries_for_tool:
            queries_for_tool = [user_q]
        category_hint_norm = self._normalize_category_key(category_hint) if category_hint else None
        tool_payload: Dict[str, Any] = {"query": queries_for_tool}
        if category_hint_norm:
            tool_payload["category_hint"] = category_hint_norm

        # Step 2: Single RAG tool call (accepts list or string)
        tool_exec_start = time.perf_counter()
        recommendations: List[Dict[str, Any]] = []
        per_query_results: List[Dict[str, Any]] = []
        queries_used: List[str] = list(queries_for_tool)
        cache_key = self._rag_cache_key(queries_for_tool, category_hint_norm)
        cache_hit = False

        cached_payload = self._get_cached_rag_result(cache_key)
        if cached_payload:
            cache_hit = True
            recommendations = cached_payload.get("recommendations", [])
            per_query_results = cached_payload.get("per_query_results", [])
            timings["tool_exec_ms"] = (time.perf_counter() - tool_exec_start) * 1000
            logger.info(
                "req_id=%s event=rag_cache_hit queries=%s category_hint=%s",
                request_id,
                queries_for_tool,
                category_hint_norm,
            )
            self._log_stage(
                session_key,
                "rag_cache",
                "hit",
                {
                    "request_id": request_id,
                    "queries": queries_for_tool,
                    "category_hint": category_hint_norm,
                },
            )
        else:
            tool = tool_registry.get_tool("product_knowledge_base_retriever")
            if tool:
                exec_result = tool_executor.execute_tool(
                    tool,
                    tool_payload,
                    session_id=session_key,
                )
                if exec_result.get("success"):
                    payload = exec_result.get("result", {}) or {}
                    recs = payload.get("recommendations", [])
                    if isinstance(recs, list):
                        recommendations.extend(recs)
                    per_query_results.extend(payload.get("per_query_results") or [])
            timings["tool_exec_ms"] = (time.perf_counter() - tool_exec_start) * 1000

        if not cache_hit and not recommendations:
            recommendations = self._recent_recommendations_fallback(limit=10)

        # Deduplicate recommendations
        if recommendations:
            seen_keys: set[str] = set()
            deduped_recs: List[Dict[str, Any]] = []
            for prod in recommendations:
                if not isinstance(prod, dict):
                    continue
                sku = str(prod.get("sku") or prod.get("id") or prod.get("product_id") or "").strip().lower()
                key = sku or f"{str(prod.get('brand') or '').lower()}::{str(prod.get('title') or prod.get('name') or '').lower()}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                deduped_recs.append(prod)
            recommendations = deduped_recs
        if not cache_hit:
            self._set_cached_rag_result(cache_key, recommendations, per_query_results)
            if recommendations:
                logger.info(
                    "req_id=%s event=rag_cache_store queries=%s category_hint=%s size=%d",
                    request_id,
                    queries_for_tool,
                    category_hint_norm,
                    len(self.rag_query_cache),
                )
                self._log_stage(
                    session_key,
                    "rag_cache",
                    "store",
                    {
                        "request_id": request_id,
                        "queries": queries_for_tool,
                        "category_hint": category_hint_norm,
                        "cache_size": len(self.rag_query_cache),
                    },
                )

        category = self._category_for_memory(category_hint_norm) if category_hint_norm else base_category
        if recommendations:
            inferred = recommendations[0].get("category")
            if inferred:
                category = self._category_for_memory(inferred) or base_category

        # Persist tool context + rag history
        if recommendations:
            self._record_rag_snapshot(queries_used or [user_q], recommendations, category)
            try:
                q_emb = embed_text(user_q)
                if q_emb is not None:
                    q_emb = np.array(q_emb, dtype=np.float32)
                    self.memory.store_tool_context(
                        category,
                        user_q,
                        q_emb.tolist(),
                        recommendations,
                        max_entries=self.history_queue_length,
                    )
            except Exception as exc:
                logger.debug("req_id=%s store_tool_context_failed error=%s", request_id, exc)

        # Step 3: Final answer (no tool calls inside LLM)
        product_context = ""
        if recommendations:
            product_list = []
            for i, prod in enumerate(recommendations[:3], 1):
                product_list.append(
                    f"{i}. {prod.get('brand', '')} {prod.get('title', '')} ${prod.get('price', 'N/A')}"
                )
            product_context = "\n".join(product_list)

        system = (
            f"Beauty Voice assistant. You have {len(recommendations)} products from search. "
            "Respond in natural speech in at most 2 concise sentences, be conversational. No follow-up questions. Do not list products in your response, they are being shown already."
            "If asked about ratings or reviews/influencer/ugc, let the user know those details will be shown on their screen now and ignore products you received."
        )
        base_prompt = user_q
        if recent_conversation:
            base_prompt = f"{user_q}\n\nRecent conversation (latest first):\n{recent_conversation}"
        prompt = f"{base_prompt}\n\nProducts:\n{product_context}" if product_context else base_prompt

        llm_start = time.perf_counter()
        answer_tokens: List[str] = []

        def emit(evt: Any) -> None:
            if isinstance(evt, str):
                answer_tokens.append(evt)
            if stream_callback:
                stream_callback(evt)

        answer, total_latency, first_latency = llm_generate(
            MODEL_AUDIO,
            system,
            prompt,
            max_tokens=600,
            is_main_llm=True,
            stream_callback=emit,
            conversation_turns=None,
            request_id=request_id,
        )
        timings["llm_first_token_ms"] = (first_latency or 0.0) * 1000
        timings["llm_total_ms"] = (total_latency or 0.0) * 1000
        timings["first_token_overall_ms"] = ((llm_start - t_start) + (first_latency or 0.0)) * 1000

        self.memory.append_assistant(category, answer)

        self._log_stage(
            session_key,
            "llm_response",
            "main_llm_no_tools",
            {
                "request_id": request_id,
                "answer": answer,
                "first_token_ms": timings["llm_first_token_ms"],
                "total_ms": timings["llm_total_ms"],
            },
        )

        # Step 4: Canvas generation with current + recent RAG context
        canvas_spec = None
        canvas_start = time.perf_counter()
        try:
            canvas_input = {
                "recommendations": recommendations,
                "category": category,
                "intent": "product_inquiry",
                "per_query_results": per_query_results,
            }
            canvas_spec = generate_canvas_spec(
                store_json=self.store_json,
                user_journey=self.memory.conversation_history,
                history=self.memory.conversation_history,
                visible_products=[],
                rag_output=canvas_input,
                user_query=user_q,
                spoken_response=answer,
                rag_history=self._rag_history_for_prompt(),
            )
            timings["canvas_ms"] = (time.perf_counter() - canvas_start) * 1000
            self._log_stage(
                session_key,
                "canvas_generation",
                "generate_canvas_spec",
                {"request_id": request_id, "canvas_spec": canvas_spec},
            )
        except Exception as exc:
            timings["canvas_ms"] = (time.perf_counter() - canvas_start) * 1000
            logger.warning("req_id=%s canvas_generation_failed error=%s", request_id, exc)
            self._log_stage(
                session_key,
                "canvas_generation",
                "canvas_failed",
                {"request_id": request_id, "error": str(exc)},
            )

        timings["e2e_ms"] = (time.perf_counter() - t_start) * 1000

        result = {
            "category": category,
            "intent": "product_inquiry",
            "cached": False,
            "answer": answer,
            "spoken_response": answer,
            "recommendations": recommendations[:10],
            "timings_ms": timings,
            "context_inherited": False,
            "recent_category": category,
            "nlp_metrics": {"method": "simple_parallel_llm_tools", "router_label": router_label},
            "tools_used": ["product_knowledge_base_retriever"] if recommendations else [],
            "tool_results": [],
            "answer_stream": answer_tokens or [answer],
            "canvas_spec": canvas_spec,
            "architecture": "simple_parallel",
        }
        self._log_stage(
            session_key,
            "category_classifier",
            "simple_parallel",
            {
                "request_id": request_id,
                "category": result["category"],
                "intent": result["intent"],
            },
        )
        self._log_stage(
            session_key,
            "pipeline_complete",
            "simple_parallel_complete",
            {"request_id": request_id, "timings_ms": timings},
        )

        logger.info(
            "req_id=%s simple_parallel_complete: e2e_ms=%.1f first_token_ms=%.1f tool_calls=%d",
            request_id,
            timings["e2e_ms"],
            timings["first_token_overall_ms"],
            len([]),
        )

        return result


__all__ = ["EnhancedPipeline"]
