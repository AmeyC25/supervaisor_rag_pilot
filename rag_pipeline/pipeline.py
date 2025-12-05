import json
import logging
import os
import time
from collections import deque, OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple, Sequence, Set
import copy

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | pipeline | %(levelname)s | %(message)s"))
    logger.addHandler(handler)

from .llm import llm_generate
from .cache import SemanticCache
from .config import (
    MODEL_EMBED,
    MODEL_RESPONSE,
    FAQ_LLM,
    FALLBACK_FAQ_LLM,
    TOPK_RETRIEVE,
    PIPELINE_LOG_LEVEL,
    MODEL_ROUTER,
    ROUTER_TIMEOUT,
    HISTORY_QUEUE_LENGTH,
)
logger.setLevel(PIPELINE_LOG_LEVEL)
from .index import EnhancedVectorIndex
# LLM functions - direct OpenAI calls are used in handle_simple_parallel
from .local_embeddings import embed_text
from .memory import Memory
from .providers import openai_client, run_ollama_chat
from .faq_search import FaqSearchClient
from .tools import tool_executor, tool_registry
from .utils import cosine
from .recommendation_system import ProductRecommendationSystem
from .hybrid_recommendation import HybridRecommendationSystem
from .canvas_agent import generate_canvas_spec
from .prompts import (
    build_product_prompt,
    build_chitchat_prompt,
    product_system_prompt,
    chitchat_system_prompt,
)
from telemetry.event_logger import event_logger
from .pipeline_constants import DIRECT_MATCH_HIGH_SCORE, PRODUCTS_FILE
from .pipeline_helpers import (
    rag_history_for_prompt,
    recent_conversation,
    recent_recommendations_fallback,
    recommendation_key,
    slim_recommendations_for_history,
)
# Unified classifier no longer used in simple parallel architecture

HYBRID_RAG_ENABLED = os.getenv("USE_HYBRID_RAG", "true").lower() in {"1", "true", "yes"}

if HYBRID_RAG_ENABLED:
    try:
        rec_system = HybridRecommendationSystem(
            default_top_k=TOPK_RETRIEVE,
        )
        logger.info("Using Hybrid RAG recommendation system (USE_HYBRID_RAG=true)")
    except Exception:
        logger.exception("Hybrid RAG initialization failed; falling back to default recommender")
        rec_system = ProductRecommendationSystem("not-set", PRODUCTS_FILE)
else:
    rec_system = ProductRecommendationSystem(
        "not-set",  # Won't error if not set
        PRODUCTS_FILE
    )
try:
    faq_search_client = FaqSearchClient()
except Exception:
    logger.exception("FAQ search client initialization failed")
    faq_search_client = None
tool_registry.add_tool_dependencies(
    {"rec_system": rec_system, "TOPK_RETRIEVE": TOPK_RETRIEVE, "faq_search": faq_search_client}
)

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
        self.faq_history: deque = deque(maxlen=self.history_queue_length * 2)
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

    def _record_faq_turn(self, role: str, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        self.faq_history.append(
            {
                "role": role,
                "text": cleaned,
                "timestamp": time.time(),
            }
        )

    def _faq_history_text(self, limit: Optional[int] = None) -> str:
        if not self.faq_history:
            return ""
        items = list(self.faq_history)
        if limit is not None:
            try:
                max_items = max(1, int(limit))
                items = items[-max_items:]
            except Exception:
                pass
        lines: List[str] = []
        for turn in items:
            role = turn.get("role", "")
            text = str(turn.get("text") or "").strip()
            if not text:
                continue
            lines.append(f"{role}: {text}")
        return "\n".join(lines)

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
        seen_queries: set[str] = set()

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
                key = recommendation_key(item)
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
                key = recommendation_key(rec)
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

    def _route_tool_or_history(
        self,
        user_q: str,
        rag_history: List[Dict[str, Any]],
        tool_contexts: List[Any],
        recent_conversation_text: str,
        request_id: str,
    ) -> Tuple[str, Dict[str, Any], float, str]:
        """
        Decide whether to reuse history, chit-chat, call a tool, or combine history + tool.
        Returns (decision, payload, elapsed_ms, raw_response).
        decision: "use_history" | "call_tool" | "history_and_tool" | "chitchat"
        payload: {"tool": <name>, "parameters": {...}, "reason": "...", "history_skus": [...]} when applicable.
        """
        start = time.perf_counter()
        cleaned = (user_q or "").strip()
        default_payload: Dict[str, Any] = {
            "decision": "call_tool",
            "tool": "product_knowledge_base_retriever",
            "parameters": {"query": [cleaned] if cleaned else []},
            "reason": "fallback_default",
        }
        if not cleaned:
            return "call_tool", default_payload, 0.0, "empty"

        # Summarize prior tool contexts for the router
        context_items: List[Dict[str, Any]] = []
        for ctx in tool_contexts[: self.history_queue_length]:
            try:
                top_products = []
                for prod in (getattr(ctx, "recommendations", None) or [])[:3]:
                    top_products.append(
                        {
                            "sku": prod.get("sku") or prod.get("id") or prod.get("product_id"),
                            "title": prod.get("title") or prod.get("name"),
                            "brand": prod.get("brand"),
                            "category": prod.get("category"),
                        }
                    )
                context_items.append(
                    {
                        "category": getattr(ctx, "category", None),
                        "query": getattr(ctx, "query", None),
                        "top_products": top_products,
                    }
                )
            except Exception:
                continue

        router_context = {
            "recent_tool_contexts": context_items,
            "rag_history": rag_history[-self.history_queue_length :],
            "recent_conversation": recent_conversation_text,
        }
        print(f"[DEBUG] Router context: {router_context}")

        system = system = (
            "You are the routing model for a beauty shopping assistant. "
            "Decide if the assistant can answer using RECENT TOOL CONTEXT alone, needs a RAG tool call, needs BOTH history + tool (e.g., compare old vs new), or is just chit-chat/smalltalk. "
            "The user message will look like:"
            "QUESTION: <text>"
            "CONTEXT: <JSON>"
            "The JSON in CONTEXT has:"
            "- \"recent_tool_context_products\": list of products the user has just seen."
            "- \"rag_history\": list of older products."
            "- \"recent_conversation\": recent chat history."
            "Each product has at least: \"sku\", \"features\" and \"title\"."
            "You MUST use this JSON as the source of truth for which products are already in context.\n\n"
            "- If the message is greeting/smalltalk and does NOT need shopping help, set decision='chitchat'. "
            "- If the user asks an FAQ/policy/support/technical question (shipping, returns, payment issues, app/account/login, how recommendations work), call tool `faq_knowledge_base_retriever` with the user's wording as the query. "
            "- If the user references a previously shown product (match by SKU/title in CONTEXT), include those SKUs in `history_skus` and prefer tool `product_detail_refetch` for them. "
            "- If a new search is needed, use tool `product_knowledge_base_retriever` with `query` (string or array). "
            "- If you get query like \"(app) The user clicked on the product: X\", treat that as a new request for details on product X using tool `product_knowledge_base_retriever`, unless and until product X SKU exists in RECENT TOOL CONTEXT/RAG_HISTORY, in which case use `product_detail_refetch`. "
            "- If the user asks for similar products to X and X exists in RECENT TOOL CONTEXT/RAG_HISTORY, build the tool query from X's FEATURES/attributes or if X is not found, use the literal product name X as the query, for tool `product_knowledge_base_retriever`. "
            "- If context already covers the follow-up, return decision `use_history` and no tool. "
            "- If user wants old + new (e.g., compare), return decision `history_and_tool` and provide tool params for the NEW search; include history_skus for the old items. "
            "Return STRICT JSON: {\"decision\":\"use_history|call_tool|history_and_tool|chitchat\",\"tool\":\"product_detail_refetch|product_knowledge_base_retriever|faq_knowledge_base_retriever\",\"parameters\":{},\"history_skus\":[],\"reason\":\"short\"}. "
            "Do not ask clarifying questions."
        )
        try:
            router_payload = json.dumps(router_context, ensure_ascii=False)
        except Exception:
            router_payload = "{}"

        user_content = f"QUESTION: {cleaned}\nCONTEXT: {router_payload}"

        raw = run_ollama_chat(
            MODEL_ROUTER,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            num_predict=200,
            timeout=ROUTER_TIMEOUT,
            format="json",
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        if not raw:
            return default_payload["decision"], default_payload, elapsed_ms, "empty_response"

        normalized = raw.strip()
        if normalized.startswith("```"):
            normalized = normalized.strip("`").strip()
            if normalized.lower().startswith("json"):
                normalized = normalized[4:].strip()

        parsed: Dict[str, Any] = {}
        try:
            parsed = json.loads(normalized)
        except Exception:
            parsed = {}

        if not isinstance(parsed, dict):
            return default_payload["decision"], default_payload, elapsed_ms, normalized

        decision = parsed.get("decision") or parsed.get("mode") or "call_tool"
        decision = decision.lower().strip()
        if decision not in {"use_history", "call_tool", "history_and_tool", "chitchat"}:
            decision = "call_tool"

        payload = {
            "tool": parsed.get("tool") or parsed.get("name"),
            "parameters": parsed.get("parameters") or parsed.get("params") or {},
            "reason": parsed.get("reason") or parsed.get("rationale") or parsed.get("comment"),
            "history_skus": parsed.get("history_skus") or parsed.get("history_products") or [],
            "decision": decision,
        }

        if decision in {"use_history", "chitchat"}:
            payload["tool"] = None
            payload["parameters"] = {}
        elif decision == "history_and_tool":
            if not payload.get("tool"):
                payload["tool"] = "product_knowledge_base_retriever"
                payload.setdefault("parameters", {"query": [cleaned]})
        elif decision == "call_tool" and not payload.get("tool"):
            payload["tool"] = "product_knowledge_base_retriever"
            if not payload.get("parameters"):
                payload["parameters"] = {"query": [cleaned]}

        return decision, payload, elapsed_ms, normalized

    def _record_rag_snapshot(
        self,
        queries: List[str],
        recommendations: List[Dict[str, Any]],
        category_hint: Optional[str],
    ) -> None:
        slim_recs = slim_recommendations_for_history(recommendations)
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

    def _latest_tool_context(self, category_hint: Optional[str]) -> Optional[Any]:
        """Return the most recent cached tool context, prioritizing the hinted category."""
        ctx = self.memory.get_latest_tool_context(self._category_for_memory(category_hint))
        if ctx:
            return ctx
        all_ctx = self.memory.get_all_recent_tool_contexts()
        if not all_ctx:
            return None
        try:
            return max(all_ctx, key=lambda c: getattr(c, "timestamp", 0.0))
        except Exception:
            return all_ctx[0]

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
        SIMPLE PARALLEL ARCHITECTURE (Router decides history reuse vs tool call)

        Flow:
        1. Routing model decides if history is sufficient or a tool is required
        2. Execute tool (RAG search or SKU refetch) if requested, otherwise reuse history context
        3. Final response via MODEL_RESPONSE using routed context; canvas uses latest RAG + history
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
        rag_history_context = rag_history_for_prompt(self.recent_rag_results)
        recent_conv_text = recent_conversation(self.memory, self.history_queue_length, skip_latest_user=True)
        tool_contexts = self.memory.get_recent_tool_contexts(base_category) or self.memory.get_all_recent_tool_contexts()

        decision, route_payload, router_ms, router_label = self._route_tool_or_history(
            user_q, rag_history_context, tool_contexts, recent_conv_text, request_id
        )
        timings["router_ms"] = router_ms
        logger.info(
            "req_id=%s event=decision_router decision=%s router_label=%r",
            request_id,
            decision,
            router_label,
        )
        logger.debug("req_id=%s router_latency_ms=%.1f label=%s", request_id, router_ms, router_label)
        self._log_stage(
            session_key,
            "intent_router",
            "decision_router",
            {
                "request_id": request_id,
                "router_label": router_label,
                "decision": decision,
                "route_payload": route_payload,
            },
        )
        router_reason = route_payload.get("reason") if isinstance(route_payload, dict) else ""
        route_tool = ""
        if isinstance(route_payload, dict):
            route_tool = route_payload.get("tool") or route_payload.get("name") or ""
        is_faq_route = route_tool == "faq_knowledge_base_retriever"
        if not is_faq_route:
            self.memory.append_user(base_category, user_q, None)
        recommendations: List[Dict[str, Any]] = []
        per_query_results: List[Dict[str, Any]] = []
        queries_used: List[str] = []
        tools_used: List[str] = []
        tool_results: List[Dict[str, Any]] = []
        context_source = "tool_call"
        cache_hit = False
        category_hint_norm: Optional[str] = None
        category = base_category

        if decision == "chitchat":
            context_source = "conversation"
            system = chitchat_system_prompt()
            chitchat_prompt = build_chitchat_prompt(user_q, recent_conv_text)
            answer_tokens: List[str] = []

            def emit_cc(evt: Any) -> None:
                if isinstance(evt, str):
                    answer_tokens.append(evt)
                if stream_callback:
                    stream_callback(evt)

            llm_start = time.perf_counter()
            answer, total_latency, first_latency = llm_generate(
                MODEL_RESPONSE,
                system,
                chitchat_prompt,
                max_tokens=120,
                is_main_llm=False,
                stream_callback=emit_cc,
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
                "nlp_metrics": {
                    "method": "simple_parallel_llm_tools",
                    "router_label": router_label,
                    "router_decision": decision,
                    "router_reason": router_reason,
                    "context_source": context_source,
                },
                "tools_used": [],
                "tool_results": [],
                "answer_stream": answer_tokens or [answer],
                "canvas_spec": None,
                "architecture": "simple_parallel",
                "context_source": context_source,
            }

        history_skus: List[str] = []
        if decision in {"use_history", "history_and_tool"}:
            ctx = self._latest_tool_context(base_category)
            if ctx:
                recommendations = copy.deepcopy(getattr(ctx, "recommendations", []) or [])
                queries_used = [getattr(ctx, "query", "")]
                category = self._category_for_memory(getattr(ctx, "category", None)) or base_category
                context_source = "history" if decision == "use_history" else "history_plus_tool"
                logger.info("req_id=%s using_history_context category=%s", request_id, category)
            else:
                # fall back to tool call only if no history
                if decision == "use_history":
                    decision = "call_tool"
                    route_payload = {
                        "tool": "product_knowledge_base_retriever",
                        "parameters": {"query": [user_q]},
                        "reason": "no_history_available",
                    }
            if isinstance(route_payload, dict):
                hs = route_payload.get("history_skus") or []
                if isinstance(hs, list):
                    history_skus = [str(x).strip() for x in hs if str(x).strip()]
            # If router didn't pass SKUs, derive from history recommendations
            if not history_skus and recommendations:
                for prod in recommendations[:2]:
                    sku = prod.get("sku") or prod.get("id") or prod.get("product_id")
                    if sku:
                        history_skus.append(str(sku).strip())

        if decision in {"call_tool", "history_and_tool"}:
            tool_name = ""
            tool_params: Dict[str, Any] = {}
            if isinstance(route_payload, dict):
                tool_name = route_payload.get("tool") or ""
                tool_params = route_payload.get("parameters") or {}
            tool_name = tool_name or "product_knowledge_base_retriever"

            tool_exec_start = time.perf_counter()

            refetched_skus: List[str] = []

            if tool_name == "faq_knowledge_base_retriever":
                raw_query_val = tool_params.get("query") if isinstance(tool_params, dict) else None
                if raw_query_val is None and isinstance(tool_params, dict):
                    raw_query_val = tool_params.get("queries") or tool_params.get("search_query")

                queries_for_tool: List[str] = []
                if isinstance(raw_query_val, str) and raw_query_val.strip():
                    queries_for_tool = [raw_query_val.strip()]
                elif isinstance(raw_query_val, (list, tuple)):
                    queries_for_tool = [str(q).strip() for q in raw_query_val if str(q).strip()]
                else:
                    queries_for_tool = [user_q]

                faq_contexts: List[Dict[str, Any]] = []
                faq_tool = tool_registry.get_tool("faq_knowledge_base_retriever")
                exec_result: Dict[str, Any] = {"success": False, "error": "faq_tool_missing"}
                if faq_tool:
                    extra_params: Dict[str, Any] = {}
                    if isinstance(tool_params, dict):
                        extra_params = {k: v for k, v in tool_params.items() if k == "top_k"}
                    exec_result = tool_executor.execute_tool(
                        faq_tool,
                        {"query": queries_for_tool, **extra_params},
                        use_cache=True,
                        session_id=session_key,
                    )
                    tool_results.append(exec_result)
                    tools_used.append(faq_tool.name)
                    if exec_result.get("success"):
                        payload = exec_result.get("result", {}) or {}
                        faq_contexts = payload.get("contexts") or []
                        per_query_results.extend(payload.get("per_query_results") or [])
                        queries_used = payload.get("queries") or queries_for_tool
                else:
                    tool_results.append(exec_result)
                timings["tool_exec_ms"] = (time.perf_counter() - tool_exec_start) * 1000
                print(f"[DEBUG] FAQ tool executed, results: {exec_result}")
                # Build context string for LLM
                context_lines: List[str] = []
                for idx, ctx in enumerate(faq_contexts[:5], 1):
                    question = str(ctx.get("question") or "").strip()
                    answer_text = str(ctx.get("answer") or ctx.get("text") or "").strip()
                    if question:
                        context_lines.append(f"FAQ {idx} Question: {question}")
                    if answer_text:
                        context_lines.append(f"FAQ {idx} Answer: {answer_text}")
                faq_context_text = "\n".join(context_lines) if context_lines else "No FAQ context available."
                print(f"[DEBUG] FAQ contexts used: {len(faq_contexts)}")
                faq_history_text = self._faq_history_text(limit=self.history_queue_length * 2)
                faq_system = (
                    "You are a precise FAQ assistant for a beauty catalog. "
                    "Use ONLY the provided FAQ context to answer. "
                    "If the context is insufficient, respond with exactly: Not enough context"
                )
                faq_prompt_parts = []
                if faq_history_text:
                    faq_prompt_parts.extend(
                        ["Recent FAQ conversation:", faq_history_text]
                    )
                faq_prompt_parts.extend(
                    [
                        f"User question: {user_q}",
                        "FAQ context:",
                        faq_context_text,
                        "Respond in 2-4 clear sentences.",
                    ]
                )
                faq_prompt = "\n\n".join(faq_prompt_parts)

                llm_start = time.perf_counter()
                answer_tokens: List[str] = []
                prefix_buffer: List[str] = []
                prefix_decided = False
                suppress_stream = False
                forwarded_initial = False
                prefix_phrase = "not enough context"

                def _flush_prefix_buffer() -> None:
                    nonlocal forwarded_initial
                    if forwarded_initial or not stream_callback:
                        return
                    if prefix_buffer:
                        stream_callback("".join(prefix_buffer))
                        forwarded_initial = True

                def emit_faq(evt: Any) -> None:
                    nonlocal prefix_decided, suppress_stream
                    if not isinstance(evt, str):
                        return
                    answer_tokens.append(evt)
                    if prefix_decided:
                        if not suppress_stream and stream_callback:
                            stream_callback(evt)
                        return
                    prefix_buffer.append(evt)
                    clean = "".join(prefix_buffer).replace("\n", " ").strip().lower()
                    # Wait for a few characters to decide; if the prefix deviates from "not enough context", start streaming.
                    if not prefix_phrase.startswith(clean):
                        prefix_decided = True
                        suppress_stream = False
                        _flush_prefix_buffer()
                        if stream_callback:
                            stream_callback(evt)
                        return
                    # If we've consumed the whole phrase, treat as insufficient context and suppress streaming.
                    if len(clean) >= len(prefix_phrase):
                        prefix_decided = True
                        suppress_stream = True
                        return
                    # If we have more than 4 chars and still matching, keep buffering until decision.
                    return

                answer, total_latency, first_latency = llm_generate(
                    FAQ_LLM,
                    faq_system,
                    faq_prompt,
                    max_tokens=220,
                    is_main_llm=True,
                    stream_callback=None,
                    request_id=request_id,
                )
                print(f"[DEBUG] FAQ LLM raw answer: {answer}")
                full_answer = "".join(answer_tokens).strip() or answer.strip()
                fallback_used = full_answer.lower().startswith("not enough context")
                if fallback_used:
                    fallback_tokens: List[str] = []

                    def emit_fb(evt: Any) -> None:
                        if isinstance(evt, str):
                            fallback_tokens.append(evt)
                            if stream_callback:
                                stream_callback(evt)

                    fallback_system = (
                        "You are an expert support assistant for a beauty retailer. "
                        "Answer using your own knowledge of the topics, common policies, troubleshooting steps, and beauty best practices. "
                        "If unsure, be honest."
                        "Be conversational and answer in no more than 2-4 sentences, keep it short and to the point."
                    )
                    fallback_history_text = self._faq_history_text(limit=self.history_queue_length * 2)
                    fallback_parts: List[str] = []
                    if fallback_history_text:
                        fallback_parts.extend(
                            ["Recent FAQ conversation:", fallback_history_text]
                        )
                    fallback_parts.append("The FAQ snippets did not cover the question.")
                    fallback_parts.append(f"Question: {user_q}")
                    fallback_prompt = "\n\n".join(fallback_parts)
                    fallback_answer, fallback_total, fallback_first = llm_generate(
                        FALLBACK_FAQ_LLM,
                        fallback_system,
                        fallback_prompt,
                        max_tokens=220,
                        is_main_llm=True,
                        stream_callback=emit_fb,
                        request_id=request_id,
                    )
                    answer = fallback_answer.strip()
                    answer_tokens = fallback_tokens or [answer]
                    timings["faq_fallback_ms"] = (fallback_total or 0.0) * 1000
                    timings["llm_first_token_ms"] = (fallback_first or 0.0) * 1000
                    timings["llm_total_ms"] = (fallback_total or 0.0) * 1000
                    timings["first_token_overall_ms"] = ((llm_start - t_start) + (fallback_first or 0.0)) * 1000
                else:
                    answer = answer.strip()
                    answer_tokens = answer_tokens or [answer]
                    timings["llm_first_token_ms"] = (first_latency or 0.0) * 1000
                    timings["llm_total_ms"] = (total_latency or 0.0) * 1000
                    timings["first_token_overall_ms"] = ((llm_start - t_start) + (first_latency or 0.0)) * 1000

                timings["e2e_ms"] = (time.perf_counter() - t_start) * 1000

                self._record_faq_turn("user", user_q)
                self._record_faq_turn("assistant", answer)

                self._log_stage(
                    session_key,
                    "llm_response",
                    "faq_answer",
                    {
                        "request_id": request_id,
                        "answer": answer,
                        "first_token_ms": timings.get("llm_first_token_ms"),
                        "total_ms": timings.get("llm_total_ms"),
                        "fallback_used": fallback_used,
                        "faq_contexts": len(faq_contexts),
                    },
                )
                self._log_stage(
                    session_key,
                    "pipeline_complete",
                    "simple_parallel_faq",
                    {"request_id": request_id, "timings_ms": timings},
                )

                return {
                    "category": base_category,
                    "intent": "faq",
                    "cached": bool(exec_result.get("cached")),
                    "answer": answer,
                    "spoken_response": answer,
                    "recommendations": [],
                    "timings_ms": timings,
                    "context_inherited": False,
                    "recent_category": base_category,
                    "nlp_metrics": {
                        "method": "faq_tool",
                        "router_label": router_label,
                        "router_decision": decision,
                        "router_reason": router_reason,
                        "context_source": "faq_tool",
                    },
                    "tools_used": tools_used,
                    "tool_results": tool_results,
                    "answer_stream": answer_tokens or [answer],
                    "canvas_spec": None,
                    "architecture": "simple_parallel",
                    "context_source": "faq_tool",
                    "tool_contexts": faq_contexts,
                    "per_query_results": per_query_results,
                }

            if tool_name == "product_detail_refetch":
                sku_val = tool_params.get("sku") if isinstance(tool_params, dict) else None
                if not sku_val and isinstance(tool_params, dict):
                    for key in ("SKU", "id", "product_id"):
                        if key in tool_params:
                            sku_val = tool_params.get(key)
                            break
                if not sku_val:
                    tool_name = "product_knowledge_base_retriever"
                    tool_params = {"query": [user_q]}
                else:
                    tool = tool_registry.get_tool("product_detail_refetch")
                    if tool:
                        exec_result = tool_executor.execute_tool(tool, {"sku": str(sku_val)}, session_id=session_key)
                        tool_results.append(exec_result)
                        tools_used.append(tool.name)
                        if exec_result.get("success"):
                            payload = exec_result.get("result", {}) or {}
                            recs = payload.get("recommendations", [])
                            if isinstance(recs, list):
                                recommendations.extend(recs)
                            per_query_results.extend(payload.get("per_query_results") or [])
                            queries_used = [f"sku:{sku_val}"]
                            category = self._category_for_memory(
                                (recs[0].get("category") if recs else None) or base_category
                            ) or base_category
                            refetched_skus.append(str(sku_val))
                    timings["tool_exec_ms"] = (time.perf_counter() - tool_exec_start) * 1000
            elif history_skus:
                # If we have history SKUs and not explicitly calling detail refetch, refresh them
                for sku_val in history_skus[:2]:
                    tool = tool_registry.get_tool("product_detail_refetch")
                    if not tool:
                        break
                    exec_result = tool_executor.execute_tool(tool, {"sku": str(sku_val)}, session_id=session_key)
                    tool_results.append(exec_result)
                    tools_used.append(tool.name)
                    if exec_result.get("success"):
                        payload = exec_result.get("result", {}) or {}
                        recs = payload.get("recommendations", [])
                        if isinstance(recs, list):
                            recommendations.extend(recs)
                        per_query_results.extend(payload.get("per_query_results") or [])
                        refetched_skus.append(str(sku_val))

            if tool_name == "product_knowledge_base_retriever":
                raw_query_val = tool_params.get("query") if isinstance(tool_params, dict) else None
                category_hint = None
                if isinstance(tool_params, dict):
                    if raw_query_val is None:
                        raw_query_val = tool_params.get("queries") or tool_params.get("search_query")
                    category_hint = tool_params.get("category_hint") or tool_params.get("category")
                category_hint_norm = self._normalize_category_key(category_hint) if category_hint else None

                queries_for_tool: List[str] = []
                if isinstance(raw_query_val, str) and raw_query_val.strip():
                    queries_for_tool = [raw_query_val.strip()]
                elif isinstance(raw_query_val, (list, tuple)):
                    queries_for_tool = [str(q).strip() for q in raw_query_val if str(q).strip()]

                if not queries_for_tool:
                    queries_for_tool = [user_q]
                tool_payload: Dict[str, Any] = {"query": queries_for_tool}
                if category_hint_norm:
                    tool_payload["category_hint"] = category_hint_norm

                cache_key = self._rag_cache_key(queries_for_tool, category_hint_norm)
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
                            use_cache=True,
                            session_id=session_key,
                        )
                        tool_results.append(exec_result)
                        tools_used.append(tool.name)
                        if exec_result.get("success"):
                            payload = exec_result.get("result", {}) or {}
                            recs = payload.get("recommendations", [])
                            if isinstance(recs, list):
                                recommendations.extend(recs)
                            per_query_results.extend(payload.get("per_query_results") or [])
                    timings["tool_exec_ms"] = (time.perf_counter() - tool_exec_start) * 1000

                if not cache_hit and not recommendations:
                    recommendations = recent_recommendations_fallback(self.recent_rag_results, limit=10)

                # Combine history queries (if any) with new queries
                if queries_used:
                    combined = list(queries_used)
                    for q in queries_for_tool:
                        if q not in combined:
                            combined.append(q)
                    queries_used = combined
                else:
                    queries_used = list(queries_for_tool)

                if not cache_hit and not recommendations:
                    tool = tool_registry.get_tool("product_knowledge_base_retriever")
                    if tool:
                        exec_result = tool_executor.execute_tool(
                            tool,
                            {"query": [user_q]},
                            use_cache=True,
                            session_id=session_key,
                        )
                        tool_results.append(exec_result)
                        tools_used.append(tool.name)
                        if exec_result.get("success"):
                            payload = exec_result.get("result", {}) or {}
                            recs = payload.get("recommendations", [])
                            if isinstance(recs, list):
                                recommendations.extend(recs)
                            per_query_results.extend(payload.get("per_query_results") or [])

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

        if not category_hint_norm:
            category_hint_norm = None
        if recommendations:
            inferred = recommendations[0].get("category")
            if inferred:
                category = self._category_for_memory(inferred) or base_category
        elif category_hint_norm:
            category = self._category_for_memory(category_hint_norm) or base_category

        if recommendations and context_source != "history":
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

        system = product_system_prompt(len(recommendations), context_source)
        prompt = build_product_prompt(
            user_q,
            recent_conv_text,
            product_context,
            context_source=context_source,
            router_reason=router_reason,
        )

        llm_start = time.perf_counter()
        answer_tokens: List[str] = []

        def emit(evt: Any) -> None:
            if isinstance(evt, str):
                answer_tokens.append(evt)
            if stream_callback:
                stream_callback(evt)

        answer, total_latency, first_latency = llm_generate(
            MODEL_RESPONSE,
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
                "context_source": context_source,
            }
            canvas_spec = generate_canvas_spec(
                store_json=self.store_json,
                user_journey=self.memory.conversation_history,
                history=self.memory.conversation_history,
                visible_products=[],
                rag_output=canvas_input,
                user_query=user_q,
                spoken_response=answer,
                rag_history=rag_history_for_prompt(self.recent_rag_results),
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
            "cached": cache_hit or context_source == "history",
            "answer": answer,
            "spoken_response": answer,
            "recommendations": recommendations[:10],
            "timings_ms": timings,
            "context_inherited": context_source in {"history", "history_plus_tool"} or cache_hit,
            "recent_category": category,
            "nlp_metrics": {
                "method": "simple_parallel_llm_tools",
                "router_label": router_label,
                "router_decision": decision,
                "router_reason": router_reason,
                "context_source": context_source,
            },
            "tools_used": tools_used if recommendations else [],
            "tool_results": tool_results,
            "answer_stream": answer_tokens or [answer],
            "canvas_spec": canvas_spec,
            "architecture": "simple_parallel",
            "context_source": context_source,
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
            len(tools_used),
        )

        return result


__all__ = ["EnhancedPipeline"]
