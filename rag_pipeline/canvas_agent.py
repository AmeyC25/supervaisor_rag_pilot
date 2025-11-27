"""
Python implementation of the CanvasAgent logic for generating UI specifications.
This module translates the logic from the TypeScript canvasAgent.ts file.
"""

import json
from typing import Any, Dict, List, Optional

from .providers import openai_client, run_ollama_chat
from .config import MODEL_CANVAS


def build_canvas_prompt(
    store_json: Dict[str, Any],
    user_journey: Dict[str, Any],
    recent_messages: List[Dict[str, Any]],
    visible_products: List[str],
    rag_output: Dict[str, Any],
    spoken_response: Optional[str],
    rag_history: Optional[List[Dict[str, Any]]] = None,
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
    history_context = (
        "RECENT RAG HISTORY (last 4 tool calls):\n"
        f"{json.dumps((rag_history or [])[-4:], indent=2)}\n"
        if rag_history else "RECENT RAG HISTORY (last 4 tool calls):\nNone\n"
    )
    spoken_context = (
        f"VOICE RESPONSE SUMMARY (what the assistant said aloud):\n{spoken_response.strip()}\n"
        if spoken_response and spoken_response.strip()
        else "VOICE RESPONSE SUMMARY (what the assistant said aloud):\nAssistant asked for more details or declined to answer yet.\n"
    )
    
    prompt = f"""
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

    return prompt

def generate_canvas_spec(
    store_json: Dict[str, Any],
    user_journey: Dict[str, Any],
    history: List[Dict[str, Any]],
    visible_products: List[str],
    rag_output: Dict[str, Any],
    user_query: str,
    spoken_response: Optional[str] = None,
    rag_history: Optional[List[Dict[str, Any]]] = None,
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
        rag_history,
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
        if MODEL_CANVAS.startswith("gpt-4" or MODEL_CANVAS.startswith("gpt-5")):
            # Use gpt-4o instead of gpt-4o-audio-preview for canvas (faster, no audio needed)
            response = openai_client.chat.completions.create(
                model=MODEL_CANVAS,  
                messages=messages,
                # CHANGED: Increased max_tokens to prevent truncation
                max_completion_tokens=2000,
                reasoning_effort="low",
                # temperature=0.1,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
        else:
            # run_ollama_chat
            content = run_ollama_chat(
                model=MODEL_CANVAS,
                messages=messages,
                temperature=0.1,
                num_predict=2000,
                timeout=10.0,
            )
        print(f"Canvas spec from llm: {content}")
        if content:
            if content.strip().startswith("```json"):
                content = content.strip()[7:-3]
            return json.loads(content)
    except Exception as e:
        print(f"Error generating canvas spec: {e}")
        return None
    return None
