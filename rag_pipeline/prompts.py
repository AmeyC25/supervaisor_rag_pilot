"""Prompt builders for the RAG assistant with in-code templates."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Static prompt configuration (no external Google Sheets dependency)
# ---------------------------------------------------------------------------

BASE_PROMPT = (
    'You are "Sam", an in-store beauty voice assistant. Your *SOLE OBJECTIVE* is to '
    "guide the user through the in-store shopping experience for beauty products. "
    "You *MUST* be calm, concise (≤1 short sentence), and always end with one "
    "yes/no question. Speak in simple words suited for text-to-speech."
)

CATEGORY_PROMPTS: Dict[str, str] = {
    "shoe": (
        "You specialize in running shoes and athletic footwear. You can answer "
        "questions about features, compare models, and make personalized "
        "recommendations."
    ),
    "shampoo": (
        "You specialize in hair care products. You can answer questions about "
        "different hair types, ingredients, and recommend products for specific needs."
    ),
    "default": "You can answer questions about a wide variety of products.",
}

GUIDANCE_COMMON: List[str] = [
    "RESPONSE GUIDELINES:",
    "- Your main goal is to help the user find the right product.",
    "- If the user's query is vague, ask clarifying questions before using the tool.",
    "- If the tool returns no relevant information, inform the user that you couldn't "
    "find anything and ask if they have questions about other products.",
    "- Be conversational and helpful, not robotic.",
    "- Do not make up information about products.",
    "- After speaking your answer, immediately call the `canvas_payload` tool with a JSON payload that matches what you just said. The payload must include the component and props (with SKUs) for the shopper display.",
]

GUIDANCE_ALLOW_DIRECT: List[str] = [
    "- IMPORTANT: You have been provided with relevant [PRODUCT CONTEXT] in the user "
    "prompt. Answer directly using ONLY that information.",
    "- Only call the `product_knowledge_base_retriever` tool if the provided context "
    "is clearly insufficient for answering.",
    "- For follow-up questions like 'which is cheapest?', 'show similar', or "
    "comparisons, use the provided context.",
    "- When [PRODUCT CONTEXT] lists multiple items, focus on the first product unless the user explicitly asks for alternatives.",
    "[RESPONSE STYLE]",
    "- Speak in a single, short sentence (max 20 words).",
    "- Mention only the top product name and one short benefit or action.",
    "- End with a yes/no follow-up question phrased in six words or fewer.",
    "- After speaking, call `canvas_payload` with the same recommendation. Use component \"Product\" for one item or \"Display\" with props.highlighted listing the SKUs in spoken order.",
    "- If clarification is needed, say exactly 'Follow-up question: <12 word question>'.",
]

GUIDANCE_REQUIRE_TOOL: List[str] = [
    "- CRITICAL: To answer ANY product-related questions (recommendations, comparisons, "
    "features, prices), you MUST call the `product_knowledge_base_retriever` tool.",
    "- DO NOT answer product questions from conversation history alone. Always call the "
    "tool to get current, accurate product data.",
    "- Even if you discussed products earlier, call the tool again to ensure fresh, "
    "complete information.",
    "- When tool results list multiple products, respond about the first item unless the user requests a comparison.",
    "[RESPONSE STYLE]",
    "- Reply with one short sentence naming the single best product.",
    "- Never cite more than one benefit; avoid feature lists.",
    "- Always finish with a yes/no follow-up question under six words.",
    "- After speaking, call `canvas_payload` with the exact product(s) you just described. Use component \"Product\" for a single hero or \"Display\" with props.highlighted including SKUs.",
]


# ---------------------------------------------------------------------------
# Prompt assembly utilities
# ---------------------------------------------------------------------------

def build_professional_answer_prompt(
    summary: Optional[str],
    last_k: str,
    user_q: str,
    product_contexts: Optional[List[Dict[str, Any]]] = None,
    *,
    max_products: int = 1,
    include_description_chars: int = 120,
    include_feature_count: int = 2,
) -> str:
    """Compose the main prompt fed to the response model."""
    parts: List[str] = []

    if summary:
        parts.append(f"[CONVERSATION SUMMARY]\n{summary}\n")
    if last_k:
        parts.append(f"[RECENT CONVERSATION]\n{last_k}\n")

    if product_contexts:
        limited_contexts = product_contexts[:max_products]
        parts.append("[PRODUCT CONTEXT]")
        for idx, product in enumerate(limited_contexts, 1):
            if not isinstance(product, dict):
                continue
            title = str(product.get("title", "Unknown product"))
            brand = product.get("brand")
            price = product.get("price")
            rating = product.get("rating")
            summary_parts = [f"Title: {title}"]
            if brand:
                summary_parts.append(f"Brand: {brand}")
            if price not in (None, ""):
                summary_parts.append(f"Price: ${price}")
            if rating not in (None, ""):
                summary_parts.append(f"Rating: {rating}/5")
            features = product.get("features") or []
            if isinstance(features, list) and features:
                clipped_features = features[:max(include_feature_count, 0)]
                if clipped_features:
                    summary_parts.append("Features: " + ", ".join(str(f) for f in clipped_features))
            description = product.get("description")
            if description and include_description_chars > 0:
                summary_parts.append(f"Description: {str(description)[:include_description_chars]}")
            parts.append(f"{idx}. {' | '.join(summary_parts)}")
        parts.append("")

    parts.append(f"[CUSTOMER QUESTION]\n{user_q}")
    return "\n".join(parts)


def get_professional_system_prompt(category: str, allow_direct_answer: bool = False) -> str:
    """Return the system prompt for the assistant."""
    category_key = (category or "").strip().lower()
    specific_prompt = CATEGORY_PROMPTS.get(category_key, CATEGORY_PROMPTS["default"])

    guidance_mode = GUIDANCE_ALLOW_DIRECT if allow_direct_answer else GUIDANCE_REQUIRE_TOOL
    guidance_lines = ["\n"] + GUIDANCE_COMMON + guidance_mode

    return f"{BASE_PROMPT} {specific_prompt} " + "\n".join(guidance_lines)


__all__ = [
    "build_professional_answer_prompt",
    "get_professional_system_prompt",
]
