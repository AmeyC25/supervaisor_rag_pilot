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


def product_system_prompt(num_recommendations: int, context_source: str) -> str:
    return (
        f"Beauty Voice assistant. Context source: {context_source}. You have {num_recommendations} products from search/history. "
        "Only answer user's current question using the provided product context. "
        "Respond in natural speech in at most 2 concise sentences, be conversational. No follow-up questions. "
        "Do not list products in your response, they are being shown already."
        "If asked about ratings or reviews/influencer/ugc, let the user know those details will be shown on their screen now and if you have their information then summarize it in 1 sentence. "
        "Do not request more tool calls; answer with what you have, and if context is empty, politely ask for a specific product or need."
    )


def build_product_prompt(
    user_q: str,
    recent_conversation: Optional[str],
    product_context: str,
    *,
    context_source: str = "tool_call",
    router_reason: str = "",
) -> str:
    base_prompt = user_q
    if recent_conversation:
        base_prompt = f"{user_q}\n\nRecent conversation (latest first):\n{recent_conversation}"
    context_lines = [
        f"Context source: {context_source}",
    ]
    if router_reason:
        context_lines.append(f"Router note: {router_reason}")
    context_block = "\n".join(context_lines)
    if product_context:
        return f"{base_prompt}\n\n{context_block}\n\nProducts:\n{product_context}"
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
        "RECENT RAG HISTORY (last 4 tool calls):\n"
        f"{json.dumps((rag_history or [])[-4:], indent=2)}\n"
        if rag_history
        else "RECENT RAG HISTORY (last 4 tool calls):\nNone\n"
    )
    spoken_context = (
        f"VOICE RESPONSE SUMMARY (what the assistant said aloud):\n{spoken_response.strip()}\n"
        if spoken_response and spoken_response.strip()
        else "VOICE RESPONSE SUMMARY (what the assistant said aloud):\nAssistant asked for more details or declined to answer yet.\n"
    )

    return f"""
You select ONE React component per turn for an in-store shopping assistant.

**CONTEXT
{journey_context}

{recent_context}

{rag_context}

{history_context}

{spoken_context}

**CATEGORIES
[
  {{ name: 'Skincare', sectionId: 'F1-SKINCARE' }},
  {{ name: 'Hair Care', sectionId: 'F1-HAIRCARE' }},
  {{ name: 'Makeup', sectionId: 'F1-MAKEUP' }},
  {{ name: 'Fragrance', sectionId: 'F1-FRAGRANCE' }},
  {{ name: 'Bath & Body', sectionId: 'F1-BATHBODY' }},
]

**DECISION PROTOCOL
Follow these steps strictly FOLLOW ALL STEPS IN ORDER

STEP 1 ANALYZE INTENT PLEASE (Select ONE OPTION ONLY)
A. COMPARISON: User specifically asks to differentiate between 2 items.
B. DEEP DIVE: User focuses on ONE item (ingredients, usage, pairing).
C. DISCOVERY: User asks for a list, category overview, or explicitly asks to leave the current product view (e.g., "show me similar").
D. SOCIAL PROOF: User specifically asks for ratings, photos, or reviews.

STEP 2 SELECT COMPONENT (ACCORDING TO STEP 1, DIRECTLY SELECT ONE COMPONENT BELOW)
1. COMPARISON (Matches "Comparison Intent")
   - Requirement: Must have 2 SKUs in the PRODUCTS list.
   - Props: {{products: [{{sku}},...], comparisonFields: [{{label, key, type}},...]}}

2. PRODUCT (Matches "Deep Dive Intent" or "Social Proof Intent")
   - Use when: Focus is on one specific item, OR user input is ambiguous ("Yes") while discussing an item.
   - Props: {{products: [{{sku}}]}}
   - Modifier Logic:
     * "reviews": true (if asking for ratings/stars)
     * "ugc": true (if asking for real photos)
     * "influencer": true (if asking for influencer opinions)
    EXAMPLE:
    If user says "Show me reviews and photos for this", and the most recent product SKU is "12345",
    output: {{"component":"Product","props":{{"products":[{{"sku":"12345"}}],"reviews":true,"ugc":true}}}} 
    IF user says "Tell me about this product", output: {{"component":"Product","props":{{"products":[{{"sku":"12345"}}]}}}}
    IF user says "What are influencer opinions on this?", output: {{"component":"Product","props":{{"products":[{{"sku":"12345"}}],"influencer":true}}}}

3. DISPLAY (Matches "Discovery Intent")
   - Use when: User explicitly asks to browse/see others.
   - MANDATORY: "section_id".
     * If a specific category is mentioned, use its ID from "CATEGORIES".
     * If no specific category is mentioned (e.g. "show me similar"), use "CURRENT_SECTION".
     * DO NOT return empty props.
   - OPTIONAL: "highlighted". Include SKUs from "PRODUCTS" list if they exist.
   - Props: {{section_id: "CATEGORY_ID", highlighted: ["sku1", "sku2", ...]}}

STEP 3 SKU LOOKUP RULES
  - Match product names from CONVERSATION to keys in PRODUCTS.
  - If RAG_OUTPUT is empty, reuse SKUs from RECENT RAG HISTORY when user references "this/it/previous one" or asks for ratings/reviews/photos again.
  - If user implies "it/this/that", resolve to the most recent referenced product.
  - Do not invent SKUs. If no valid SKU is found, return empty arrays.

STEP 4 OUTPUT
Return ONLY valid JSON:
{{"component":"Display"|"Product"|"Comparison","props":{{...}}}}
    """


__all__ = [
    "chitchat_system_prompt",
    "build_chitchat_prompt",
    "product_system_prompt",
    "build_product_prompt",
    "build_canvas_prompt",
]
