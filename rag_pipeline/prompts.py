from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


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
        f"You are SAM, a concise, conversational beauty assistant. You talk precise and to the point. Do not repeat yourself unless asked.  "
        f"Context source: {context_source}. You received {num_recommendations} products from search/history. "

        # Core directive
        "Your top priority is to answer ONLY the user's latest query using the provided product context. "
        "Treat any prior conversation as reference only; never respond to earlier user questions. "
        "If conversation history appears, it is for tone/continuity only and must never change what question you are answering. "
        "Keep every response to maximum two concise sentences. Never exceed two sentences. "
        "Do not ask follow-up questions unless the product context is insufficient; in that case ask exactly ONE concise clarifying question without saying the context is insufficient. "

        # Product interaction rules
        "Do NOT list products in your response. additionally, never recommend products on your own unless the user explicitly asks for recommendations. in such a case ask them that they will be highlighted on their screen, ask them to choose from them. "
        "When asked for all products for a particular category, inform the user that those products will be shown on their screen now(with names and image visible only) and to view a specific product the user will ask you that product name or click on it. "
        "when particular product is asked for, Product details (names, features, etc.) will appear on the user's screen, so reference them naturally without enumerating. "

        # Ratings / influencers / UGC
        "If the user asks about ratings, reviews, influencers, or UGC: Just say that it will appear on their screen now, if available. "

        # Name matching
        "Be tolerant of mispronounced or approximate product names; infer intended matches from the provided context. "

        # Answer style
        "Be friendly, helpful, and succinct. No filler language, no disclaimers, no meta-comments."
    )


def build_product_prompt(
    user_q: str,
    recent_conversation: Optional[str],
    product_context: str,
    *,
    context_source: str = "tool_call",
    router_reason: str = "",
) -> str:
    base_prompt = f"**Current user question**: {user_q}"
    if recent_conversation:
        base_prompt += (
            "\n\nConversation history (latest first, reference only - do NOT answer these past turns):\n"
            f"{recent_conversation}"
        )
    context_lines = [
        f"Context source: {context_source}",
    ]
    if router_reason:
        context_lines.append(f"Router note: {router_reason}")
    context_block = "\n".join(context_lines)
    print("PRODUCT CONTEXT:", repr(product_context))
    if product_context:
        return f"{base_prompt}\n\n{context_block}\n\nContext payload:\n{product_context}"
    return f"{base_prompt}\n\n{context_block}"


def build_canvas_prompt(
    store_json: Dict[str, Any],
    user_journey: Dict[str, Any],
    recent_messages: List[Dict[str, Any]],
    visible_products: List[str],
    rag_output: Dict[str, Any],
    spoken_response: Optional[str],
    rag_history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    journey_context = f"USER JOURNEY CACHE (USER'S PROGRESS):\n{json.dumps(user_journey, indent=2)}\n"
    recent_context = "RECENT MESSAGES (latest last, up to 5):\n"
    if recent_messages:
        recent_context += "\n".join([f"- {m['role'].upper()}: {m['text']}" for m in recent_messages])
    else:
        recent_context = "RECENT MESSAGES: none\n"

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

    rag_context = f"RETRIEVED PRODUCT CONTEXT:\n{json.dumps(simplified_recommendations, indent=2)}\n"
    history_context = (
        "RECENT RAG HISTORY (last 5 tool calls):\n"
        f"{json.dumps((rag_history or [])[-5:], indent=2)}\n"
        if rag_history
        else "RECENT RAG HISTORY (last 5 tool calls):\nNone\n"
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

{history_context}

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
   - Prefer SKUs from RAG_OUTPUT.recommendations; otherwise pull the most recent SKUs from RECENT RAG HISTORY.
   - Pronouns ("this/it/previous one") refer to the most recently referenced product.
   - Never invent SKUs. If none are found, keep products/highlighted empty but still return a valid component with required props.
4) Output JSON ONLY (no prose, no markdown):
   {{"component":"Display"|"Product"|"Comparison","props":{{...}}, "reason":"..."}}
   - Display: props.section_id required (match category, else CURRENT_SECTION or "F1-SKINCARE"); props.highlighted optional list of SKUs.
   - Product: props.products is an array of one object with "sku". Add reviews/ugc/influencer booleans only when user asked.
   - Comparison: props.products must include two sku objects; comparisonFields optional.
   always list your reasons for the output. 
Note:
- If the user asks to show products for a category (only when the user asked like "show me skincare/haircare/makeup/fragrance/perfumes/Bath & Body" and nothing specific is asked like skincare for xyz reason or xyz brand etc.), use component "Display" with section_id matching that category and do not highlight any products, otherwise highlight products as per normal logic.
- If no products are found at all, return component "Display" with CURRENT_SECTION and do not highlight any products
    """


__all__ = [
    "chitchat_system_prompt",
    "build_chitchat_prompt",
    "product_system_prompt",
    "build_product_prompt",
    "build_canvas_prompt",
]
