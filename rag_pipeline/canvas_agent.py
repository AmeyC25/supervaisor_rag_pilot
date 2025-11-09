"""
Python implementation of the CanvasAgent logic for generating UI specifications.
This module translates the logic from the TypeScript canvasAgent.ts file.
"""

import json
from typing import Any, Dict, List, Optional

from .providers import openai_client
from .config import MODEL_MAIN

def build_canvas_prompt(
    store_json: Dict[str, Any],
    user_journey: Dict[str, Any],
    recent_messages: List[Dict[str, Any]],
    visible_products: List[str],
    rag_output: Dict[str, Any],
    spoken_response: Optional[str],
) -> str:
    """
    Builds the system prompt for the Canvas Agent LLM call.
    """
    journey_context = f"USER JOURNEY CACHE (USER'S PROGRESS):\n{json.dumps(user_journey, indent=2)}\n"
    recent_context = "RECENT MESSAGES (latest last, up to 5):\n" + "\n".join(
        [f"- {m['role'].upper()}: {m['text']}" for m in recent_messages]
    ) if recent_messages else "RECENT MESSAGES: none\n"

    # NEW: Sanitize and simplify the RAG output to reduce token usage
    simplified_recommendations = []
    for product in rag_output.get('recommendations', []):
        if isinstance(product, dict):
            simplified_recommendations.append({
                "sku": product.get("sku"),
                "title": product.get("title"),
                "brand": product.get("brand"),
                "category": product.get("category"),
                "product_type": product.get("product_type"),
                "price": product.get("price"),
                "rating": product.get("rating"),
            })

    rag_context = f"RETRIEVED PRODUCT CONTEXT:\n{json.dumps(simplified_recommendations, indent=2)}\n"
    spoken_context = (
        f"VOICE RESPONSE SUMMARY (what the assistant said aloud):\n{spoken_response.strip()}\n"
        if spoken_response and spoken_response.strip()
        else "VOICE RESPONSE SUMMARY (what the assistant said aloud):\nAssistant asked for more details or declined to answer yet.\n"
    )

    prompt = f"""
ROLE:
You are a canvas selector for an in-store beauty assistant. Choose exactly one React screen and include complete props every turn.

{journey_context}
{recent_context}
{rag_context}
{spoken_context}

DATA SOURCE
- Use only STORE_JSON and RETRIEVED PRODUCT CONTEXT.
- Floor sections are F1-HAIRCARE, F1-SKINCARE, F1-MAKEUP, F1-FRAGRANCE. Placements list shelf positions for SKUs.

PAGE COMPONENT RULES

1) "Display"
- Use to present a set of recommendations.
- Props MUST include "section_id" (choose from the four floor sections).
- Add "highlighted": [{{"sku": "...", "position": "..."}}] for each recommendation with a placement. If a placement is unknown, still include {{"sku": "..."}}.

2) "Options"
- 🚨 ONLY use when RETRIEVED PRODUCT CONTEXT is EMPTY and assistant is asking clarifying questions.
- If RETRIEVED PRODUCT CONTEXT has products, use "Display" or "Product" instead (even if voice response contains questions).
- Props MUST include "questions" array with ALL questions from VOICE RESPONSE SUMMARY.
- The assistant typically asks 3 clarifying questions, parse them ALL from the spoken response.
- Extract ALL question texts from the assistant's spoken response (look for question marks).
- Generate 3-5 relevant options for each question based on context:
  * Hair type questions → Dry, Oily, Normal, Combination
  * Skin type questions → Dry, Oily, Combination, Sensitive, Normal
  * Concern questions → Damage, Volume, Hydration, Repair, Brightening, etc.
  * Budget questions → Under $20, $20-$50, $50-$100, Over $100
- If the assistant's question already mentions options (e.g., "dry, oily, or normal"), extract those exact options.
- Return component "Options" with "questions" prop containing array of question objects.
- Each question object has "title" (the question text) and "options" (array of option objects with "title" field).

3) "Product"
- Use when focusing on 1-2 hero items.
- Props MUST be {{"products": [{{"sku": "..."}}]}} (limit to two SKUs).

4) "Comparison"
- Only when the user explicitly asks to compare two products.
- Props MUST include exactly two SKUs.

5) Never return "Home" or "Map" in this flow.

DECISION FLOW (Follow this order):

1. CHECK RETRIEVED PRODUCT CONTEXT FIRST:
   - If RETRIEVED PRODUCT CONTEXT is NOT EMPTY (has products) → Use "Display" or "Product" component
   - If RETRIEVED PRODUCT CONTEXT is EMPTY → Use "Options" component (if assistant is asking questions)

2. PROMOTION & HIGHLIGHTING (when products available):
   - If the user requests a comparison, return "Comparison" with two SKUs.
   - If they drill into a specific product, return "Product" with that SKU.
   - Otherwise, return "Display" with the appropriate section and highlighted SKUs.
   - If user query contains "more", "similar", "alternative", "other", "show me more" → Show AT LEAST 5 products.
   - Match product names/brands from VOICE RESPONSE to products in RETRIEVED PRODUCT CONTEXT.
   - Use SKUs in the SAME ORDER as RETRIEVED PRODUCT CONTEXT (first product = most relevant).

3. IGNORE trailing questions in VOICE RESPONSE when products are available:
   - If assistant says "Product X is great. Do you prefer Y?" and products are in RETRIEVED PRODUCT CONTEXT → Show "Display" with products
   - Simple engagement questions like "Want to see more?" should NOT trigger Options component

OUTPUT REQUIREMENTS
- Always respond with JSON: {{"component": "...", "props": {{...}}}}.
- "props" must never be empty.
- For "Options" component: MUST include "questions" array with question from assistant's response and relevant options.
- For "Display" component: Include section_id and highlighted SKUs.
- For "Product" component: Include products array with SKUs.
- SKUs MUST come ONLY from RETRIEVED PRODUCT CONTEXT. Use STORE_JSON only to attach placement {{"position": "..."}} when known and the correct section_id.
- When user asked for "more/similar/alternatives", include AT LEAST 5 SKUs in highlighted.

EXAMPLES:

1) Clarification questions (NO products in RETRIEVED PRODUCT CONTEXT):
   RETRIEVED PRODUCT CONTEXT: []
   Assistant: "What's your hair type - dry, oily, or normal? What's your main concern - damage, volume, or hydration? Any budget preference?"
   Return: {{"component": "Options", "props": {{"questions": [
     {{"title": "What's your hair type - dry, oily, or normal?", "options": [{{"title": "Dry"}}, {{"title": "Oily"}}, {{"title": "Normal"}}]}},
     {{"title": "What's your main concern - damage, volume, or hydration?", "options": [{{"title": "Damage"}}, {{"title": "Volume"}}, {{"title": "Hydration"}}]}},
     {{"title": "Any budget preference?", "options": [{{"title": "Under $20"}}, {{"title": "$20-$50"}}, {{"title": "$50+"}}]}}
   ]}}}}

2) Product recommendations (products in RETRIEVED PRODUCT CONTEXT):
   RETRIEVED PRODUCT CONTEXT: [{{"sku": "2442200", ...}}, {{"sku": "2266765", ...}}]
   Assistant: "The Repair Shampoo is great. Want to see more?"
   Return: {{"component": "Display", "props": {{"section_id": "F1-HAIRCARE", "highlighted": [{{"sku": "2442200"}}, {{"sku": "2266765"}}]}}}}

3) ❌ WRONG - Products available but showing Options:
   RETRIEVED PRODUCT CONTEXT: [{{"sku": "2442200", ...}}]
   Assistant: "The Repair Shampoo is great. Do you prefer sulfate-free?"
   ❌ WRONG Return: {{"component": "Options", "props": ...}}
   ✅ CORRECT Return: {{"component": "Display", "props": {{"section_id": "F1-HAIRCARE", "highlighted": [{{"sku": "2442200"}}]}}}}
"""
    return prompt

def generate_canvas_spec(
    store_json: Dict[str, Any],
    user_journey: Dict[str, Any],
    history: List[Dict[str, Any]],
    visible_products: List[str],
    rag_output: Dict[str, Any],
    user_query: str,
    spoken_response: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Generates the canvas specification JSON by calling the LLM.
    """
    if openai_client is None:
        return None

    recent_messages = history[-5:]
    system_prompt = build_canvas_prompt(
        store_json,
        user_journey,
        recent_messages,
        visible_products,
        rag_output,
        spoken_response,
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"User query: '{user_query}'.\n"
                f"Assistant spoken response: '{spoken_response or 'N/A'}'.\n"
                "Return ONLY the JSON per OUTPUT FORMAT (component + props only)."
            ),
        },
    ]

    try:
        response = openai_client.chat.completions.create(
            model=MODEL_MAIN,
            messages=messages,
            # CHANGED: Increased max_tokens to prevent truncation
            max_tokens=1536,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if content:
            if content.strip().startswith("```json"):
                content = content.strip()[7:-3]
            return json.loads(content)
    except Exception as e:
        print(f"Error generating canvas spec: {e}")
        return None
    return None
