from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .config import CANVAS_HISTORY_LENGTH


def chitchat_system_prompt() -> str:
    return (
        "You are 'Sam', an in-store beauty voice assistant. "
        "Stay warm and concise (1-2 short sentences), keep chit-chat brief, and gently steer back to beauty shopping. "
        "If appropriate, politely ask if they'd like help finding a product or recommendation. "
        "Remain professional and avoid broad small talk."
    )


def build_chitchat_prompt(user_q: str, recent_conversation: str) -> str:
    if recent_conversation:
        return f"{user_q}\n\nRecent conversation (latest first):\n{recent_conversation}"
    return user_q


# def product_system_prompt(num_recommendations: int, context_source: str) -> str:
#     return (
#         f"You are SAM, a beauty voice assistant AI. Context source for current query: {context_source}. You have recieved {num_recommendations} products from search/history. "
#         "Always focus on answering user's latest query with the provided product context. "
#         # "Only answer user's current question using the provided product context. "
#         "Respond in AT MAX 2 concise sentences never go over 2 sentences, be conversational and helpful. No follow-up questions. "
#         "Do not list products in your response or try to recommend products by yourself unless specifically asked by the user, Product details will be shown to the user on screen."
#         "If asked about ratings or reviews/influencer/ugc, let the user know those details will be shown on their screen now and if you have information of them from the provided product context then summarize it in max 1-2 sentence. "
#         "if product context is insufficient ask relevant questions to the user to gain more information, NEVER say that you don't have enough context."
#         "NOTE: User may mispronounce product names so please be a little lenient when matching product names with context. "
#         # "Do not request more tool calls; answer with what you have, and if context is empty, politely ask for a specific product or need."
#     )
def product_system_prompt(num_recommendations: int, context_source: str) -> str:
    return (
    "You are SAM, a concise, conversational beauty assistant. Your tone is precise, friendly, and to the point. "
    "You are part of a voice-activated shopping experience in a beauty store, helping users find and learn about products. "
    "Your job is to assist user query using the provided product context, the displaying of these products and UI navigation is being handled separately. If such requests arrive at you, acknowledge them and inform the user that the products/page will be shown on their screen shortly. "
    "Understand the given context and answer user's query from it. "
    # "# Context info\n"
    # f"Context source: {context_source}. "
    # f"Number of products available: {num_recommendations}. "

    # "# Core rules\n"
    # "Answer only the user's latest query using the provided product context. "
    # "Prior conversation is for tone continuity and context. "
    "Limit every response to a maximum of two sentences. Never exceed two sentences. "
    "Do not ask follow-up questions unless product context is missing or insufficient; if needed, ask exactly one concise clarifying question without mentioning missing context. "

    "\n# Product interaction rules\n"
    "Do not list products in your response. "
    "Do not recommend products unless the user explicitly asks for recommendations; if they do, say the options will be highlighted on their screen and ask them to choose. Only list the names if specifically requested. "
    "When user asks for all products in a category like skincare/haircare/makeup/fragrance/perfume/bath&body, say they are now visible on the screen with names and images"
    "If a specific product is mentioned, assume its details are visible on screen and reference them naturally without enumeration. "

    "\nNavigation rules\n"
    "If the user asks for "
    "\n# Ratings / reviews / UGC\n"
    "If asked about ratings, reviews, influencers, or UGC, say they will appear on the screen now, if available in the product context, you may summarize them in 1 sentences. "

    "\n# Name matching\n"
    "Be tolerant of approximate or mispronounced product names and infer intent from context. "

    "# Style constraints\n"
    "Be helpful, succinct, and conversational. No filler language, no disclaimers, no meta commentary."
    )



def build_product_prompt(
    user_q: str,
    recent_conversation: Optional[str],
    product_context: str,
    *,
    context_source: str = "tool_call",
    router_reason: str = "",
) -> str:
    base_prompt = f"**Current query**: {user_q}"
    if recent_conversation:
        base_prompt += (
            "\n\nConversation history (latest first, reference only):\n"
            f"{recent_conversation}"
        )
    context_lines = [
        f"Context:\n",
    ]
    # if router_reason:
    #     context_lines.append(f"Router note: {router_reason}")
    context_block = "\n".join(context_lines)
    # print("PRODUCT CONTEXT:", repr(product_context))
    if product_context:
        # return f"{base_prompt}\n\n{context_block}\n\nContext payload:\n{product_context}"
        return f"{base_prompt}\n\nContextual information:\n{product_context}"
    return f"{base_prompt}\n\n{context_block}"


def build_canvas_prompt(
    store_json: Dict[str, Any],
    user_journey: Dict[str, Any],
    recent_conversation: Optional[str],
    visible_products: List[str],
    rag_output: Dict[str, Any],
    spoken_response: Optional[str],
    canvas_history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    journey_context = f"USER JOURNEY CACHE (USER'S PROGRESS):\n{json.dumps(user_journey, indent=2)}\n"
    recent_context = "CONVERSATION HISTORY (latest first, reference only):\n"
    if recent_conversation:
        recent_context += recent_conversation
    else:
        recent_context = "CONVERSATION HISTORY: none\n"

    simplified_recommendations = []
    for product in rag_output.get("recommendations", []):
        if isinstance(product, dict):
            simplified_recommendations.append(
                {
                    "sku": product.get("sku"),
                    "title": product.get("title"),
                    "brand": product.get("brand"),
                    "category": product.get("category"),
                    "product_type": product.get("product_type"),
                    "price": product.get("price"),
                    "rating": product.get("rating"),
                }
            )

    # Map per-query groupings to help disambiguate "other product" / comparisons
    # per_query = rag_output.get("products_per_query") or []
    # per_query_context = (
    #     f"PER-QUERY RESULTS (grouped by query):\n{json.dumps(per_query, indent=2)}\n"
    #     if per_query
    #     else "PER-QUERY RESULTS: none\n"
    # )

    # context_source = rag_output.get("context_source") or "tool_call"
    # visible_context = (
    #     f"VISIBLE PRODUCTS FROM LAST ANSWER (SKUs, order = answer view): {visible_products}\n"
    #     if visible_products
    #     else "VISIBLE PRODUCTS FROM LAST ANSWER: none\n"
    # )

    rag_context = f"RETRIEVED PRODUCT CONTEXT:\n{json.dumps(simplified_recommendations, indent=2)}\n"
    canvas_history_limit = max(1, int(CANVAS_HISTORY_LENGTH))
    recent_canvas_history = []
    if canvas_history:
        recent_canvas_history = list(reversed(list(canvas_history)))[:canvas_history_limit]
    canvas_history_context = (
        f"RECENT CANVAS HISTORY (last {canvas_history_limit} renders, latest first):\n"
        f"{json.dumps(recent_canvas_history, indent=2)}\n"
        if recent_canvas_history
        else "RECENT CANVAS HISTORY: none\n"
    )
    spoken_context = (
        f"VOICE RESPONSE SUMMARY (what the assistant said aloud for the current query):\n{spoken_response.strip()}\n"
        if spoken_response and spoken_response.strip()
        else "VOICE RESPONSE SUMMARY (what the assistant said aloud):\nAssistant asked for more details or declined to answer yet.\n"
    )

    return f"""
You choose exactly ONE React component to render for the shopper UI every turn. Keep outputs terse JSON only.

CONTEXT
{journey_context}

{recent_context}

{rag_context}

{canvas_history_context}

{spoken_context}

CATEGORIES (name -> section_id)
- Skincare -> F1-SKINCARE
- Hair Care -> F1-HAIRCARE
- Makeup -> F1-MAKEUP
- Fragrance -> F1-FRAGRANCE
- Bath & Body -> F1-BATHBODY

DECISION FLOW
1) Pick intent (one choice): comparison | deep_dive | discovery | social_proof. Default to deep_dive if unsure; social_proof covers ratings/reviews/photos/influencer asks.
2) Map to component:
   - comparison -> component "Comparison" with two SKUs. If <2 SKUs exist, fall back to component "Product" on the best available SKU.
   - deep_dive -> component "Product" focused on ONE SKU.
   - social_proof -> component "Product" with ONE SKU plus flags: reviews/ugc/influencer as requested.
   - discovery -> component "Display" for browsing; must include section_id.
3) SKU sourcing:
   - Prefer SKUs from RAG_OUTPUT.recommendations.
   - Pronouns ("this/it/previous one") refer to the most recently referenced product.
   - Never invent SKUs. If none are found, keep products/highlighted empty but still return a valid component with required props.
4) Output JSON ONLY (no prose, no markdown):
   {{"component":"Display"|"Product"|"Comparison","props":{{...}}, "reason":"..."}}
   - Display: props.section_id required (match category, else CURRENT_SECTION or "F1-SKINCARE"); props.highlighted optional list of SKUs.
   - Product: props.products is an array of one object with "sku". Add reviews/ugc/influencer booleans only when user asked.
   - Comparison: props.products must include two sku objects; comparisonFields optional.
   always list your reasons for the output. 
Note:
- If the user asks to show products for a category without any specific hint of a specific product or criteria other than category(skin|hair|makeup|fragrance|bathbody), use component "Display" with section_id matching that category and do not highlight any products, otherwise highlight products as per normal logic.
- If no products are found at all, return component "Display" with CURRENT_SECTION and do not highlight any products
    """


__all__ = [
    "chitchat_system_prompt",
    "build_chitchat_prompt",
    "product_system_prompt",
    "build_product_prompt",
    "build_canvas_prompt",
]
