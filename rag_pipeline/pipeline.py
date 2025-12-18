import json
import logging
import os
import time
from collections import deque, OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple, Sequence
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
    MODEL_RESPONSE,
    MODEL_RESPONSE_BASE_URL,
    FAQ_LLM,
    FAQ_LLM_BASE_URL,
    FALLBACK_FAQ_LLM,
    FALLBACK_FAQ_LLM_BASE_URL,
    TOPK_RETRIEVE,
    PIPELINE_LOG_LEVEL,
    MODEL_ROUTER,
    MODEL_ROUTER_BASE_URL,
    ROUTER_TIMEOUT,
    HISTORY_QUEUE_LENGTH,
    CANVAS_HISTORY_LENGTH,
)
logger.setLevel(PIPELINE_LOG_LEVEL)
from .index import EnhancedVectorIndex
# LLM functions - direct OpenAI calls are used in handle_simple_parallel
from .local_embeddings import embed_text
from .memory import Memory
from .providers import get_openai_client
from .faq_search import FaqSearchClient
from .tools import tool_executor, tool_registry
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
    recent_conversation,
    recent_recommendations_fallback,
    slim_recommendations_for_history,
)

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
        self.canvas_history_length = max(1, int(CANVAS_HISTORY_LENGTH))
        self.recent_rag_results: deque = deque(maxlen=self.history_queue_length)
        self.rag_query_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self.faq_history: deque = deque(maxlen=self.history_queue_length * 2)
        self.canvas_history: deque = deque(maxlen=self.canvas_history_length)
        self.cached_product_limit = max(1, self.history_queue_length * 3)
        self.recent_cached_products: deque = deque(maxlen=self.cached_product_limit)
        # Load store_json once
        try:
            with open(os.path.join(os.path.dirname(__file__), "..", "product.json"), "r", encoding="utf-8") as f:
                self.store_json = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.store_json = {}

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

    @staticmethod
    def _is_faq_route(route_payload: Any) -> bool:
        if not isinstance(route_payload, dict):
            return False
        tool_name = route_payload.get("tool") or route_payload.get("name") or ""
        return str(tool_name).strip() == "faq_knowledge_base_retriever"

    @staticmethod
    def _extract_tool_and_params(route_payload: Any) -> Tuple[str, Dict[str, Any]]:
        if not isinstance(route_payload, dict):
            return "", {}
        return (
            route_payload.get("tool") or route_payload.get("name") or "",
            route_payload.get("parameters") or {},
        )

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
    def _normalize_sku_value(value: Any) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        return text.lower() if text else ""

    @staticmethod
    def _sku_key(prod: Dict[str, Any]) -> str:
        return EnhancedPipeline._normalize_sku_value(
            prod.get("sku") or prod.get("id") or prod.get("product_id")
        )

    @staticmethod
    def _clean_cached_product(prod: Dict[str, Any]) -> Dict[str, Any]:
        features = prod.get("features") or []
        if isinstance(features, str):
            features = [features]
        return {
            "sku": prod.get("sku") or prod.get("id") or prod.get("product_id"),
            "title": prod.get("title") or prod.get("name"),
            "brand": prod.get("brand"),
            "category": prod.get("category"),
            "features": features,
        }

    @staticmethod
    def _extract_canvas_skus(canvas_spec: Optional[Dict[str, Any]]) -> List[str]:
        if not isinstance(canvas_spec, dict):
            return []
        props = canvas_spec.get("props") or {}
        skus: List[str] = []

        def _add_sku(value: Any) -> None:
            if value is None:
                return
            text = str(value).strip()
            if text:
                skus.append(text)

        products = props.get("products")
        if isinstance(products, list):
            for item in products:
                if isinstance(item, dict):
                    _add_sku(item.get("sku") or item.get("id") or item.get("product_id"))
                else:
                    _add_sku(item)

        highlighted = props.get("highlighted") or props.get("highlighted_products")
        if isinstance(highlighted, list):
            for item in highlighted:
                if isinstance(item, dict):
                    _add_sku(item.get("sku") or item.get("id") or item.get("product_id"))
                else:
                    _add_sku(item)

        if "sku" in props:
            _add_sku(props.get("sku"))

        seen: set[str] = set()
        ordered: List[str] = []
        for sku in skus:
            if sku in seen:
                continue
            seen.add(sku)
            ordered.append(sku)
        return ordered

    def _update_recent_cached_products(
        self,
        recommendations: Sequence[Dict[str, Any]],
        canvas_spec: Optional[Dict[str, Any]],
        refetched_skus: Sequence[str],
        *,
        allow_new_products: bool,
    ) -> None:
        canvas_skus = self._extract_canvas_skus(canvas_spec)
        if not canvas_skus and not refetched_skus:
            return

        rec_sku_map: Dict[str, Dict[str, Any]] = {}
        for prod in recommendations:
            if not isinstance(prod, dict):
                continue
            cleaned = self._clean_cached_product(prod)
            key = self._sku_key(cleaned)
            if key and key not in rec_sku_map:
                rec_sku_map[key] = cleaned

        existing_list = [
            self._clean_cached_product(prod)
            for prod in self.recent_cached_products
            if isinstance(prod, dict)
        ]
        existing_map: Dict[str, Dict[str, Any]] = {}
        for prod in existing_list:
            key = self._sku_key(prod)
            if key and key not in existing_map:
                existing_map[key] = prod

        ordered_keys: List[str] = []
        for sku in refetched_skus:
            key = self._normalize_sku_value(sku)
            if key:
                ordered_keys.append(key)
        for sku in canvas_skus:
            key = self._normalize_sku_value(sku)
            if key:
                ordered_keys.append(key)

        seen: set[str] = set()
        unique_keys: List[str] = []
        for key in ordered_keys:
            if key in seen:
                continue
            seen.add(key)
            unique_keys.append(key)

        if not unique_keys:
            return

        refetch_set = {
            self._normalize_sku_value(sku) for sku in refetched_skus if self._normalize_sku_value(sku)
        }
        promoted: List[Dict[str, Any]] = []
        for key in unique_keys:
            prod = rec_sku_map.get(key) or existing_map.get(key)
            if not prod:
                continue
            if key in refetch_set:
                promoted.append(prod)
                continue
            if key in existing_map:
                promoted.append(prod)
                continue
            if allow_new_products:
                promoted.append(prod)

        if not promoted:
            return

        promoted_keys = {self._sku_key(prod) for prod in promoted if self._sku_key(prod)}
        remaining = [prod for prod in existing_list if self._sku_key(prod) not in promoted_keys]
        combined = promoted + remaining
        max_len = self.recent_cached_products.maxlen or len(combined)
        self.recent_cached_products = deque(combined[:max_len], maxlen=max_len)

    def _build_router_context_payload(self, recent_conversation_text: str) -> Dict[str, Any]:
        """Create the structured context payload shared with the router (and optionally the responder)."""
        return {"recent_conversation": recent_conversation_text}

    @staticmethod
    def _score_to_confidence(score: float) -> float:
        if score <= 0:
            return 0.0
        return min(1.0, score / DIRECT_MATCH_HIGH_SCORE)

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

    def _category_for_memory(self, category: Optional[str]) -> str:
        normalized = self._normalize_category_key(category)
        return normalized if normalized else "general"

    def _route_tool_or_history(
        self,
        user_q: str,
        recent_conversation_text: str,
        request_id: str,
        router_context: Optional[Dict[str, Any]] = None,
        session_key: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any], float, str]:
        """
        Decide whether to reuse history, chit-chat, call a tool, or combine history + tool.
        Returns (decision, payload, elapsed_ms, raw_response).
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

        router_context = router_context or self._build_router_context_payload(recent_conversation_text)
        
        if session_key:
            self._log_stage(session_key, "router_context", payload=router_context)
        
        system = (
            "You are the routing model for a beauty shopping assistant. "
            "Decide if the assistant can answer using RECENT CONVERSATION context alone, needs a RAG tool call, needs BOTH history + tool (e.g., compare old vs new), or is just chit-chat/smalltalk. "
            "The user message will look like:"
            "QUESTION: <text>"
            "CONTEXT: <JSON>"            
            "The JSON in CONTEXT contains:"
            "- 'recent_conversation': recent chat history, formatted as"
            "'RECENT_TURNS (latest first, user/assistant pairs with timestamps):'"
            "Product context is embedded inline under assistant turns as:"
            "'Product Shown on Screen (assistant @ <timestamp>): {<product JSON>}'"

                "Each product JSON includes at least:"
                "- 'sku'"
                "- 'title'"
                "- 'features'"

            "Each product has at least: \"sku\", \"features\" and \"title\"."
            "You MUST use this JSON as the source of truth for which products are already in context.\n\n"
            "If the user refers implicitly (‘reviews now', ‘this product', etc.), use the most recent Product Shown on this turn"
            "- If the message is greeting/smalltalk and does NOT need shopping, navigation or have any doubts to help with, set decision='chitchat'. "
            "- If the user asks an FAQ/policy/support/technical question (shipping, returns, payment issues, app/account/login, how recommendations work), call tool `faq_knowledge_base_retriever` with the user's wording as the query. "
            "- If the user references a previously shown product (match by SKU/title in CONTEXT), use tool `product_detail_refetch` for them with the `SKU`(string) as the parameter. "
            "- If a new search is needed, use tool `product_knowledge_base_retriever` with `query` (string or array). "
            "- If you get query like \"(app) The user clicked on the product: X\", treat that as a new request for details on product X using tool `product_knowledge_base_retriever`, unless and until product X SKU exists in the embedded product context, in which case use `product_detail_refetch`. "
            "- If the user asks for similar products to X and X exists in the embedded product context, build the tool query from X's FEATURES/attributes or if X is not found, use the literal product name X as the query, for tool `product_knowledge_base_retriever`. "
            "- If context already covers the follow-up, return decision `use_history` and no tool. "
            "- If user wants old + new (e.g., compare), return decision `history_and_tool` and provide tool params for the NEW search; include history_skus for the old items. "
            "Return STRICT JSON: {\"decision\":\"use_history|call_tool|history_and_tool|chitchat\",\"tool\":\"product_detail_refetch|product_knowledge_base_retriever|faq_knowledge_base_retriever\",\"parameters\":{},\"history_skus\":[],\"reason\":\"short\"}. "
            "Do not ask clarifying questions."
        )
#         system = """You are the routing model for a beauty shopping assistant.

# Your job is to decide whether the assistant can answer using RECENT CONVERSATION
# context alone, needs a RAG tool call, needs BOTH history + tool (e.g., compare old vs new),
# or is just chit-chat/smalltalk.

# The user message will look like:
# QUESTION: <text>
# CONTEXT: <JSON>

# The JSON in CONTEXT contains:
# - "recent_conversation": recent chat history, formatted as
#   "RECENT_TURNS (latest first, user/assistant pairs with timestamps):".

#   Product context is embedded inline under assistant turns as:
#   "Product Shown on Screen (assistant @ <timestamp>): {<product JSON>}"

# Each product JSON includes at least:
# - "sku"
# - "title"
# - "features"

# You MUST use this JSON as the source of truth for which products are already in context.

# IMPORTANT RESOLUTION RULES (MUST FOLLOW):

# 1. MULTIPLE PRODUCTS ACROSS TURNS
#    - When more than one assistant turn includes "Product Shown on Screen":
#      • For implicit follow-ups (e.g., "reviews", "ingredients", "details", "this", "now"),
#        ALWAYS resolve the request to the MOST RECENT Product Shown on Screen.
#      • Do NOT select an older product unless the user explicitly names a different
#        product title or SKU.

# 2. EXPLICIT VS IMPLICIT REFERENCES
#    - Explicit reference = user names a product title or SKU.
#    - Implicit reference = user says "this", "that", "now", "reviews", etc.
#    - Implicit references MUST resolve to the most recent Product Shown on Screen.

# 3. TITLE / SKU MISMATCH HANDLING
#    - If the user explicitly names a product, but the Product Shown on Screen
#      does NOT match that title or SKU:
#        • Prefer the explicitly named product IF it exists elsewhere in CONTEXT.
#        • Otherwise, treat it as a new search using product_knowledge_base_retriever
#          with the literal product name.

# 4. OLDER CONTEXT
#    - Any OLDER_CONTEXT_SUMMARY is background only.
#    - It MUST NOT override "Product Shown on Screen" from recent_conversation.

# DECISION RULES:

# - If the message is greeting/smalltalk and does NOT require shopping or assistance,
#   set decision = "chitchat".

# - If the user asks an FAQ/policy/support/technical question
#   (shipping, returns, payments, app/account/login, how recommendations work),
#   call tool "faq_knowledge_base_retriever" using the user's wording as the query.

# - If the user references a product that already exists in CONTEXT
#   (resolved using the rules above), call tool "product_detail_refetch"
#   with parameters: { "SKU": "<sku>" }.

# - If a new product search is required, call tool
#   "product_knowledge_base_retriever" with "query" (string or array).

# - If the user asks for similar products to X:
#     • If X exists in CONTEXT, build the query from X's FEATURES.
#     • Otherwise, use the literal product name X as the query.

# - If the context already fully answers the user's follow-up,
#   return decision = "use_history" and do NOT call any tool.

# - If the user wants old + new information (e.g., comparisons),
#   return decision = "history_and_tool", include history_skus for old items,
#   and provide tool parameters for the new search.

# OUTPUT FORMAT (STRICT — NO EXTRA TEXT):

# {
#   "decision": "use_history | call_tool | history_and_tool | chitchat",
#   "tool": "product_detail_refetch | product_knowledge_base_retriever | faq_knowledge_base_retriever",
#   "parameters": {},
#   "history_skus": [],
#   "reason": "short"
# }

# Do NOT ask clarifying questions.
# """

        try:
            router_payload = json.dumps(router_context, ensure_ascii=False)
        except Exception:
            router_payload = "{}"

        user_content = f"QUESTION: {cleaned}\nCONTEXT: {router_payload}"

        if session_key:
            # Capture router prompts for visualization/debugging.
            self._log_stage(
                session_key,
                "intent_router",
                "router_prompt",
                {
                    "request_id": request_id,
                    "system_prompt": system,
                    "user_prompt": user_content,
                },
            )
        print("****__________________________****")
        print("Router system:", system)
        print("Router user_content:", user_content)
        print("****__________________________****")
        client = get_openai_client(MODEL_ROUTER_BASE_URL) or get_openai_client()
        raw = ""
        if client is None:
            logger.warning("router_llm_missing_client")
        else:
            try:
                resp = client.chat.completions.create(
                    model=MODEL_ROUTER,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_content},
                    ],
                    reasoning_effort = 'low',
                    temperature=0.0,
                    max_tokens=500,
                    response_format={"type": "json_object"},
                    timeout=ROUTER_TIMEOUT,
                )
                if resp and resp.choices:
                    raw = resp.choices[0].message.content or ""
            except Exception as exc:
                logger.warning("router_llm_failed model=%s error=%s", MODEL_ROUTER, exc)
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

    def _handle_chitchat_flow(
        self,
        user_q: str,
        recent_conv_text: str,
        base_category: str,
        t_start: float,
        request_id: str,
        session_key: str,
        timings: Dict[str, float],
        router_label: str,
        router_reason: str,
        stream_callback: Optional[Callable[[str], None]],
    ) -> Dict[str, Any]:
        """Isolated handling for chitchat-only turns."""
        context_source = "conversation"
        system = chitchat_system_prompt()
        chitchat_prompt = build_chitchat_prompt(user_q, recent_conv_text)
        
        # Log the chitchat prompt into structured logs
        self._log_stage(
            session_key,
            "llm_input",
            "chitchat_prompt",
            {
                "request_id": request_id,
                "prompt": chitchat_prompt,
                "context_source": context_source,
                "system_prompt": system,
            }
        )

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
            model_base_url=MODEL_RESPONSE_BASE_URL,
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
                "router_decision": "chitchat",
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

    def _handle_faq_flow(
        self,
        user_q: str,
        route_payload: Dict[str, Any],
        base_category: str,
        session_key: str,
        request_id: str,
        t_start: float,
        timings: Dict[str, float],
        router_label: str,
        router_decision: str,
        router_reason: str,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Isolated handling for FAQ routes, including fallback."""
        tools_used: List[str] = []
        tool_results: List[Dict[str, Any]] = []
        per_query_results: List[Dict[str, Any]] = []
        queries_used: List[str] = []

        tool_name, tool_params = self._extract_tool_and_params(route_payload)
        tool_exec_start = time.perf_counter()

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
        # print(f"[DEBUG] FAQ tool executed, results: {exec_result}")

        context_lines: List[str] = []
        for idx, ctx in enumerate(faq_contexts[:5], 1):
            question = str(ctx.get("question") or "").strip()
            answer_text = str(ctx.get("answer") or ctx.get("text") or "").strip()
            if question:
                context_lines.append(f"FAQ {idx} Question: {question}")
            if answer_text:
                context_lines.append(f"FAQ {idx} Answer: {answer_text}")
        faq_context_text = "\n".join(context_lines) if context_lines else "No FAQ context available."
        
        faq_history_text = self._faq_history_text(limit=self.history_queue_length * 2)
        faq_system = (
            "You are a precise FAQ assistant for a beauty catalog. "
            "Use ONLY the provided FAQ context to answer. "
            "If the context is insufficient, respond with exactly: Not enough context"
        )
        faq_prompt_parts: List[str] = []
        if faq_history_text:
            faq_prompt_parts.extend(["Recent FAQ conversation:", faq_history_text])
        faq_prompt_parts.extend(
            [
                f"User question: {user_q}",
                "FAQ context:",
                faq_context_text,
                "Respond in 2-4 clear sentences.",
            ]
        )
        faq_prompt = "\n\n".join(faq_prompt_parts)

        # Log FAQ prompt
        self._log_stage(
            session_key,
            "llm_input",
            "faq_prompt",
            {
                "request_id": request_id,
                "prompt": faq_prompt,
                "tool_results_count": len(faq_contexts),
                "system_prompt": faq_system,
            }
        )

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
            if not prefix_phrase.startswith(clean):
                prefix_decided = True
                suppress_stream = False
                _flush_prefix_buffer()
                if stream_callback:
                    stream_callback(evt)
                return
            if len(clean) >= len(prefix_phrase):
                prefix_decided = True
                suppress_stream = True
                return
            return

        answer, total_latency, first_latency = llm_generate(
            FAQ_LLM,
            faq_system,
            faq_prompt,
            max_tokens=220,
            # is_main_llm=True,
            model_base_url=FAQ_LLM_BASE_URL,
            stream_callback=emit_faq,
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
                fallback_parts.extend(["Recent FAQ conversation:", fallback_history_text])
            fallback_parts.append("The FAQ snippets did not cover the question.")
            fallback_parts.append(f"Question: {user_q}")
            fallback_prompt = "\n\n".join(fallback_parts)
            
            # Log Fallback prompt
            self._log_stage(
                session_key,
                "llm_input",
                "faq_fallback_prompt",
                {
                    "request_id": request_id,
                    "prompt": fallback_prompt,
                    "system_prompt": fallback_system,
                }
            )
            
            fallback_answer, fallback_total, fallback_first = llm_generate(
                FALLBACK_FAQ_LLM,
                fallback_system,
                fallback_prompt,
                max_tokens=220,
                # is_main_llm=True,
                model_base_url=FALLBACK_FAQ_LLM_BASE_URL,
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
                "router_decision": router_decision,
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
        recent_conv_text = recent_conversation(
            self.memory,
            self.history_queue_length,
            truncate=0,
            skip_latest_user=False,
        )

        cached_products = list(self.recent_cached_products)
        router_conv_text = recent_conversation(
            self.memory,
            self.history_queue_length,
            truncate=0,
            skip_latest_user=False,
            product_queue=cached_products,
        )
        router_context_payload = self._build_router_context_payload(router_conv_text)

        # Log Router Input Payload in structured logs
        self._log_stage(
            session_key, 
            "router_context", 
            "input_payload", 
            {
                "request_id": request_id,
                "router_payload": router_context_payload,
                "recent_conversation": router_conv_text,
            }
        )

        decision, route_payload, router_ms, router_label = self._route_tool_or_history(
            user_q, router_conv_text, request_id, router_context_payload, session_key
        )
        timings["router_ms"] = router_ms
        logger.info(
            "req_id=%s event=decision_router decision=%s router_label=%r",
            request_id,
            decision,
            router_label,
        )
        logger.info("req_id=%s router_latency_ms=%.1f label=%s", request_id, router_ms, router_label)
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
        is_faq_route = self._is_faq_route(route_payload)
        if not is_faq_route:
            self.memory.append_user(base_category, user_q, None)
        recommendations: List[Dict[str, Any]] = []
        per_query_results: List[Dict[str, Any]] = []
        queries_used: List[str] = []
        tools_used: List[str] = []
        tool_results: List[Dict[str, Any]] = []
        context_source = "tool_call"
        cache_hit = False
        refetched_skus: List[str] = []
        knowledge_tool_used = False
        detail_refetch_used = False
        category_hint_norm: Optional[str] = None
        category = base_category

        if decision == "chitchat":
            return self._handle_chitchat_flow(
                user_q,
                recent_conv_text,
                base_category,
                t_start,
                request_id,
                session_key,
                timings,
                router_label,
                router_reason,
                stream_callback,
            )

        if is_faq_route:
            return self._handle_faq_flow(
                user_q,
                route_payload if isinstance(route_payload, dict) else {},
                base_category,
                session_key,
                request_id,
                t_start,
                timings,
                router_label,
                decision,
                router_reason,
                stream_callback,
            )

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
            tool_name, tool_params = self._extract_tool_and_params(route_payload)
            tool_params = tool_params or {}
            tool_name = tool_name or "product_knowledge_base_retriever"

            tool_exec_start = time.perf_counter()

            if tool_name == "product_detail_refetch":
                sku_values: List[str] = []
                if isinstance(tool_params, dict):
                    raw_skus: List[Any] = []
                    for key in ("sku", "SKU", "id", "product_id"):
                        if key in tool_params:
                            raw_skus.append(tool_params.get(key))
                    skus_param = tool_params.get("skus") or tool_params.get("SKUs") or tool_params.get("sku_list")
                    if isinstance(skus_param, (list, tuple)):
                        raw_skus.extend(skus_param)
                    elif isinstance(skus_param, str) and skus_param.strip():
                        raw_skus.append(skus_param)
                    for sval in raw_skus:
                        sval_str = str(sval).strip()
                        if sval_str:
                            sku_values.append(sval_str)
                    sku_values = list(dict.fromkeys(sku_values))
                if not sku_values:
                    tool_name = "product_knowledge_base_retriever"
                    tool_params = {"query": [user_q]}
                else:
                    tool = tool_registry.get_tool("product_detail_refetch")
                    if tool:
                        for sku_val in sku_values:
                            exec_result = tool_executor.execute_tool(
                                tool, {"sku": str(sku_val)}, session_id=session_key
                            )
                            tool_results.append(exec_result)
                            tools_used.append(tool.name)
                            if exec_result.get("success"):
                                payload = exec_result.get("result", {}) or {}
                                recs = payload.get("recommendations", [])
                                if isinstance(recs, list):
                                    recommendations.extend(recs)
                                per_query_results.extend(payload.get("per_query_results") or [])
                                queries_used.append(f"sku:{sku_val}")
                                if recs:
                                    category = self._category_for_memory(
                                        (recs[0].get("category") if recs else None) or base_category
                                    ) or base_category
                                detail_refetch_used = True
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
                        detail_refetch_used = True
                        refetched_skus.append(str(sku_val))

            if tool_name == "product_knowledge_base_retriever":
                knowledge_tool_used = True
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
        def _key_for_prod(prod: Dict[str, Any]) -> str:
            sku_val = str(prod.get("sku") or prod.get("id") or prod.get("product_id") or "").strip().lower()
            if sku_val:
                return sku_val
            brand = str(prod.get("brand") or "").strip().lower()
            title = str(prod.get("title") or prod.get("name") or "").strip().lower()
            return f"{brand}::{title}".strip(":")

        def _clean_product(prod: Dict[str, Any], include_reviews: bool) -> Dict[str, Any]:
            entry = copy.deepcopy(prod)
            if not include_reviews:
                entry.pop("reviews", None)
            key = _key_for_prod(prod)
            if refetched_skus and key and key in {s.lower() for s in refetched_skus}:
                entry.setdefault("context_origin", "refetch")
            elif knowledge_tool_used:
                entry.setdefault("context_origin", "search")
            elif context_source in {"history", "history_plus_tool"}:
                entry.setdefault("context_origin", "history")
            return entry

        def _format_products_for_prompt(include_reviews: bool, limit: int) -> List[Dict[str, Any]]:
            refetch_set = {str(sku).strip().lower() for sku in refetched_skus if str(sku).strip()}
            ordered: List[Dict[str, Any]] = []
            seen_keys: set[str] = set()
            for prod in recommendations:
                if not isinstance(prod, dict):
                    continue
                key = _key_for_prod(prod)
                if refetch_set and key and key in refetch_set and key not in seen_keys:
                    ordered.append(prod)
                    if key:
                        seen_keys.add(key)
            for prod in recommendations:
                if not isinstance(prod, dict):
                    continue
                key = _key_for_prod(prod)
                if key and key in seen_keys:
                    continue
                ordered.append(prod)
                if key:
                    seen_keys.add(key)

            formatted: List[Dict[str, Any]] = []
            for prod in ordered:
                if not isinstance(prod, dict):
                    continue
                formatted.append(_clean_product(prod, include_reviews))
                if len(formatted) >= max(1, limit):
                    break
            return formatted

        unique_refetched_skus = list(dict.fromkeys(refetched_skus))
        has_refetch = detail_refetch_used or bool(unique_refetched_skus)
        has_new_products = knowledge_tool_used and context_source != "history"
        mixed_refetch_and_new = has_refetch and has_new_products

        include_reviews = True
        if mixed_refetch_and_new:
            include_reviews = False
        elif has_refetch and not has_new_products:
            include_reviews = True
        elif has_new_products:
            include_reviews = False

        # If multiple queries were executed, expand limit to cover top results per query (up to 5 each)
        dynamic_limit = 5
        if queries_used and len(queries_used) > 1 and knowledge_tool_used:
            dynamic_limit = min(len(recommendations), 5 * len(queries_used))
        elif has_refetch:
            dynamic_limit = max(len(refetched_skus), 5)

        products_for_prompt: List[Dict[str, Any]] = []
        if recommendations:
            products_for_prompt = _format_products_for_prompt(include_reviews, limit=dynamic_limit)

        products_per_query: List[Dict[str, Any]] = []
        if per_query_results:
            for entry in per_query_results:
                q = entry.get("query") or entry.get("sku") or ""
                recs = entry.get("recommendations") or []
                if not recs and entry.get("product"):
                    recs = [entry.get("product")]
                cleaned: List[Dict[str, Any]] = []
                for prod in recs:
                    if not isinstance(prod, dict):
                        continue
                    cleaned.append(_clean_product(prod, include_reviews))
                    if len(cleaned) >= 5:
                        break
                if cleaned:
                    products_per_query.append({"query": q, "products": cleaned})
        
        context_payload: Dict[str, Any] = {
            "context_source": context_source,
            "products": products_for_prompt,
            "include_reviews": include_reviews,
        }
        if router_reason:
            context_payload["router_note"] = router_reason
        if queries_used:
            context_payload["queries"] = queries_used
        if has_refetch:
            context_payload["refetched_skus"] = unique_refetched_skus
        if products_per_query and len(products_per_query) > 1:
            context_payload["products_per_query"] = products_per_query
        if context_source in {"history", "history_plus_tool"} and router_context_payload:
            context_payload["routed_context"] = router_context_payload

        product_context = json.dumps(context_payload, ensure_ascii=False, indent=2)

        num_products_for_prompt = len(products_for_prompt) if products_for_prompt else len(recommendations)
        system = product_system_prompt(num_products_for_prompt, context_source)
        prompt = build_product_prompt(
            user_q,
            recent_conv_text,
            product_context,
            context_source=context_source,
            router_reason=router_reason,
        )
        print("_________________________________________________")
        print("SYSTEM ===", system)
        print("PROMPT ===", prompt)
        print("_________________________________________________")
        # Log LLM Inputs (including product lists for comparison)
        self._log_stage(
            session_key,
            "llm_input",
            "prompt_construction",
            {
                "request_id": request_id,
                "context_payload": context_payload,
                "full_prompt": prompt,
                "system_prompt": system,
                "llm_visible_products": [{"sku": p.get("sku"), "title": p.get("title")} for p in products_for_prompt]
            }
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
            max_tokens=300,
            is_main_llm=True,
            model_base_url=MODEL_RESPONSE_BASE_URL,
            stream_callback=emit,
            conversation_turns=None,
            request_id=request_id,
            reasoning_effort="low"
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
                "llm_products": products_for_prompt,
                "category": category,
                "intent": "product_inquiry",
                "per_query_results": per_query_results,
                "context_source": context_source,
                # "include_reviews": include_reviews,
                "products_per_query": products_per_query,
            }
            
            # Log Canvas Input (Comparison Point)
            self._log_stage(
                session_key,
                "canvas_generation",
                "input_audit",
                {
                    "request_id": request_id,
                    "canvas_recommendations_count": len(recommendations),
                    "llm_products_count": len(products_for_prompt),
                    "discrepancy_check": {
                        "llm_view": [{"sku": p.get("sku"), "title": p.get("title")} for p in products_for_prompt],
                        "canvas_view": [{"sku": p.get("sku"), "title": p.get("title")} for p in recommendations]
                    }
                }
            )

            canvas_spec = generate_canvas_spec(
                store_json=self.store_json,
                user_journey=self.memory.conversation_history,
                recent_conversation=recent_conv_text,
                visible_products=[],
                rag_output=canvas_input,
                user_query=user_q,
                spoken_response=answer,
                canvas_history=list(self.canvas_history),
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

        self._update_recent_cached_products(
            recommendations,
            canvas_spec,
            refetched_skus,
            allow_new_products=knowledge_tool_used,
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

        # Persist canvas history for navigation cues
        if result.get("canvas_spec"):
            try:
                if not self.canvas_history or self.canvas_history[-1] != result["canvas_spec"]:
                    self.canvas_history.append(result["canvas_spec"])
            except Exception:
                pass

        logger.info(
            "req_id=%s simple_parallel_complete: e2e_ms=%.1f first_token_ms=%.1f tool_calls=%d",
            request_id,
            timings["e2e_ms"],
            timings["first_token_overall_ms"],
            len(tools_used),
        )

        return result


__all__ = ["EnhancedPipeline"]
