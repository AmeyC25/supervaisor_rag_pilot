"""Unified LLM-powered classifier for intent/category/follow-up/preference extraction."""

from __future__ import annotations

import json
import textwrap
import time
from typing import Any, Dict, Optional, Tuple, List

from .config import MODEL_SMALL
from .llm import llm_generate


def _strip_json_block(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON object from raw LLM text (handles fenced code blocks)."""
    if not text:
        return None

    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        trimmed = []
        for line in lines:
            if line.strip().startswith("```"):
                continue
            trimmed.append(line)
        cleaned = "\n".join(trimmed).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        # attempt to locate first JSON object in text
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = cleaned[start : end + 1]
            try:
                return json.loads(snippet)
            except Exception:
                return None
        return None


class UnifiedClassifier:
    """Leverages a small/medium LLM to infer routing signals in a single call."""

    def __init__(self, model: str = MODEL_SMALL):
        self.model = model

    def analyze(
        self,
        user_query: str,
        *,
        conversation_summary: str,
        recent_preferences: Dict[str, Dict[str, str]],
        recent_category: Optional[str],
        last_product_titles: List[str],
        request_id: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, float]]:
        """Return LLM-derived metadata + timing info."""

        system = (
            "You are the routing brain for our beauty assistant. Read the latest user turn and emit routing "
            "signals as JSON only. Decide whether the user is asking about a specific product, whether this is a "
            "follow-up to the most recent item, which category it belongs to, and whether we must ask clarifying "
            "questions before searching.\n"
            "Always return JSON with this schema:\n"
            "{\n"
            '  \"intent\": \"product_inquiry|follow_up|clarifying|chitchat|other\",\n'
            '  \"category\": \"haircare|skincare|makeup|fragrance|tools|general\",\n'
            '  \"category_confidence\": 0.0-1.0,\n'
            '  \"is_followup\": true|false,\n'
            '  \"followup_reason\": \"<optional short text>\",\n'
            '  \"direct_product_candidate\": true|false,\n'
            '  \"direct_product_confidence\": 0.0-1.0,\n'
            '  \"direct_product_signals\": {\"sku\": \"<sku or null>\", \"title\": \"<name or null>\", \"brand\": \"<brand or null>\"},\n'
            '  \"needs_clarification\": true|false,\n'
            '  \"clarification_topics\": [\"product_focus\", \"budget\", ...],\n'
            '  \"preferences\": {\"<slot>\": \"<value>\"},\n'
            '  \"notes\": \"<optional routing hints or empty string>\"\n'
            "}\n"
            "Guidelines:\n"
            "- CRITICAL RULE: For ambiguous follow-up queries (\"similar\", \"more\", \"other options\", \"alternatives\", \"any more\", \"cheaper\", \"price of it\"), "
            "ALWAYS use the 'Previously inferred category' field. Set is_followup=true and category_confidence=0.95.\n"
            "- Example: If 'Previously inferred category: haircare' and user asks 'any similar product?', you MUST return category='haircare'.\n"
            "- Example: If 'Previously inferred category: skincare' and user asks 'show me more', you MUST return category='skincare'.\n"
            "- Example: If 'Previously inferred category: makeup' and user asks 'cheaper one?', you MUST return category='makeup'.\n"
            "- Only switch categories if user EXPLICITLY mentions a new category (\"show me skincare instead\", \"let's look at makeup now\").\n"
            "- Set direct_product_candidate=true when the user references a concrete product name, SKU, or unmistakable title/brand. "
            "Estimate confidence 0-1.\n"
            "- is_followup=true when the user requests more detail (price, usage, confirmation, comparisons, alternatives, similar items) about the most recent product or category.\n"
            "- needs_clarification=true only if we should ask structured questions before recommending (generic category requests, missing goals).\n"
            "- clarification_topics should list which slots to collect (e.g., product_focus, finish_preference, hair_goal, budget).\n"
            "- preferences should capture explicit user statements (hair_type: \"curly\", budget: \"affordable\", etc.).\n"
            "- If unsure about any field, return null or an empty structure.\n"
        )

        history_block = conversation_summary.strip() or "No prior conversation."

        prefs_block = json.dumps(recent_preferences, indent=2) if recent_preferences else "{}"
        product_hint = ", ".join(last_product_titles[:3]) if last_product_titles else "None"

        prompt = textwrap.dedent(
            f"""
            Conversation history (latest first):
            {history_block}

            Stored preferences by category:
            {prefs_block}

            Most recently mentioned products: {product_hint}
            Previously inferred category: {recent_category or "unknown"}

            New user query: {user_query}

            Produce the JSON object exactly as specified.
            """
        ).strip()

        t0 = time.perf_counter()
        answer, elapsed, _ = llm_generate(
            self.model,
            system,
            prompt,
            max_tokens=512,
            request_id=request_id,
            is_main_llm=False,
        )
        timings = {
            "classifier_total_ms": (time.perf_counter() - t0) * 1000,
            "classifier_llm_ms": elapsed * 1000 if elapsed is not None else 0.0,
        }

        payload = _strip_json_block(answer)
        return payload, timings
