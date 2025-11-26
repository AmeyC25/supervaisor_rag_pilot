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

#     prompt = f"""
# ROLE:
# You are a canvas selector for an in-store beauty assistant. Choose exactly one React screen and include complete props every turn.

# {journey_context}
# {recent_context}
# {rag_context}
# {spoken_context}

# DATA SOURCE
# - Use only STORE_JSON and RETRIEVED PRODUCT CONTEXT.
# - Floor sections are F1-HAIRCARE, F1-SKINCARE, F1-MAKEUP, F1-FRAGRANCE. Placements list shelf positions for SKUs.

# 🚨 CRITICAL: NEVER return "Options" component. Clarification questions are disabled in canvas.

# VAGUE QUERY DETECTION:
# - If USER QUERY is vague, noise, or unintelligible (e.g., "(sound of bottle opening)", "umm", "uh", background noise), return: {{"component": "None"}}
# - If RETRIEVED PRODUCT CONTEXT is EMPTY and no valid products → return: {{"component": "None"}}
# - Only generate canvas when there are actual products to display

# PAGE COMPONENT RULES

# 1) "Display"
# - Use to present a set of recommendations.
# - Props MUST include "section_id" (choose from the four floor sections).
# - Add "highlighted": [{{"sku": "...", "position": "..."}}] for each recommendation with a placement. If a placement is unknown, still include {{"sku": "..."}}.

# 2) "Product"
# - Use when focusing on 1-2 hero items.
# - Props MUST be {{"products": [{{"sku": "..."}}]}} (limit to two SKUs).

# 3) "Comparison"
# - Only when the user explicitly asks to compare two products.
# - Props MUST include exactly two SKUs.

# 4) "None"
# - Return {{"component": "None"}} when:
#   * USER QUERY is vague/noise (e.g., "(sound of bottle opening)", "umm", "uh")
#   * RETRIEVED PRODUCT CONTEXT is empty
#   * No valid products to display

# 5) Never return "Home", "Map", or "Options" components.

# DECISION FLOW (Follow this order):

# 1. CHECK USER QUERY:
#    - If USER QUERY is vague/noise (e.g., "(sound of bottle opening)", "umm", "uh") → return {{"component": "None"}}
#    - If USER QUERY is valid → proceed to step 2

# 2. CHECK RETRIEVED PRODUCT CONTEXT:
#    - If RETRIEVED PRODUCT CONTEXT is EMPTY (no products) → return {{"component": "None"}}
#    - If RETRIEVED PRODUCT CONTEXT is NOT EMPTY (has products) → Use "Display" or "Product" component

# 3. PROMOTION & HIGHLIGHTING (when products available):
#    - If the user requests a comparison, return "Comparison" with two SKUs.
#    - If they drill into a specific product, return "Product" with that SKU.
#    - Otherwise, return "Display" with the appropriate section and highlighted SKUs.
   
#    DISPLAY RULES (how many products to show):
#    - 🚨 GENERIC queries (e.g., "I need shampoo", "show me lipstick", "looking for moisturizer") → Show AT LEAST 10 products
#    - User asks for "more", "similar", "alternative", "other", "show me more" → Show AT LEAST 10 products
#    - User asks for specific features (e.g., "matte red lipstick under $20") → Show 3-5 products
#    - User asks to compare → Show 2 products in Comparison component
#    - User asks about one specific product → Show 1-2 products in Product component
   
#    - Match product names/brands from VOICE RESPONSE to products in RETRIEVED PRODUCT CONTEXT.
#    - Use SKUs in the SAME ORDER as RETRIEVED PRODUCT CONTEXT (first product = most relevant).

# 4. IGNORE all questions in VOICE RESPONSE:
#    - Even if assistant asks questions, ONLY focus on products
#    - NEVER return "Options" component
#    - If products available → Show "Display" or "Product" component
#    - If no products → return {{"component": "None"}}

# OUTPUT REQUIREMENTS
# - Respond with JSON: {{"component": "...", "props": {{...}}}}.
# - For "Display" component: Include section_id and highlighted SKUs. Props must not be empty.
# - For "Product" component: Include products array with SKUs. Props must not be empty.
# - For "None" component: Can have empty props or omit props entirely.
# - SKUs MUST come ONLY from RETRIEVED PRODUCT CONTEXT. Use STORE_JSON only to attach placement {{"position": "..."}} when known and the correct section_id.

# PRODUCT COUNT RULES:
# - 🚨 GENERIC user queries ("I need shampoo", "show me lipstick", "looking for moisturizer") → Include AT LEAST 10 SKUs in highlighted
# - User asks for "more/similar/alternatives" → Include AT LEAST 10 SKUs in highlighted
# - Specific queries with filters → Include 3-5 SKUs
# - If RETRIEVED PRODUCT CONTEXT has fewer products, use all available products

# EXAMPLES:

# 1) Vague/noise query (return None):
#    USER QUERY: "(sound of bottle opening)"
#    RETRIEVED PRODUCT CONTEXT: []
#    Return: {{"component": "None"}}

# 2) No products available (return None):
#    USER QUERY: "I need shampoo"
#    RETRIEVED PRODUCT CONTEXT: []
#    Assistant: "I couldn't find any products matching those criteria."
#    Return: {{"component": "None"}}

# 3) Product recommendations - GENERIC query (show at least 10):
#    USER QUERY: "I need shampoo" (generic query)
#    RETRIEVED PRODUCT CONTEXT: [{{"sku": "2442200", ...}}, {{"sku": "2266765", ...}}, {{"sku": "1234567", ...}}, {{"sku": "7654321", ...}}, {{"sku": "1111111", ...}}, {{"sku": "2222222", ...}}, {{"sku": "3333333", ...}}, {{"sku": "4444444", ...}}, {{"sku": "5555555", ...}}, {{"sku": "6666666", ...}}, {{"sku": "7777777", ...}}, {{"sku": "8888888", ...}}]
#    Assistant: "The Repair Shampoo is great. Want to see more?"
#    Return: {{"component": "Display", "props": {{"section_id": "F1-HAIRCARE", "highlighted": [{{"sku": "2442200"}}, {{"sku": "2266765"}}, {{"sku": "1234567"}}, {{"sku": "7654321"}}, {{"sku": "1111111"}}, {{"sku": "2222222"}}, {{"sku": "3333333"}}, {{"sku": "4444444"}}, {{"sku": "5555555"}}, {{"sku": "6666666"}}]}}}}
#    Note: Shows 10 products for generic query

# 4) Product recommendations - "more/similar" query (show at least 10):
#    USER QUERY: "show me more options"
#    RETRIEVED PRODUCT CONTEXT: [15 products available]
#    Return: {{"component": "Display", "props": {{"section_id": "F1-HAIRCARE", "highlighted": [... 10+ SKUs ...]}}}}

# 5) ❌ WRONG - Never return Options component:
#    RETRIEVED PRODUCT CONTEXT: [{{"sku": "2442200", ...}}]
#    Assistant: "The Repair Shampoo is great. Do you prefer sulfate-free?" (asking question)
#    ❌ WRONG Return: {{"component": "Options", "props": ...}}
#    ✅ CORRECT Return: {{"component": "Display", "props": {{"section_id": "F1-HAIRCARE", "highlighted": [{{"sku": "2442200"}}]}}}}

# 6) Vague query with products (still show products):
#    USER QUERY: "umm" (vague but products were retrieved)
#    RETRIEVED PRODUCT CONTEXT: [{{"sku": "2442200", ...}}] (from previous search)
#    ✅ CORRECT: If products exist, show them
#    Return: {{"component": "Display", "props": {{"section_id": "F1-HAIRCARE", "highlighted": [{{"sku": "2442200"}}]}}}}
# """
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
        # Use gpt-4o instead of gpt-4o-audio-preview for canvas (faster, no audio needed)
        response = openai_client.chat.completions.create(
            model="gpt-5-nano",  # Use regular gpt-4o for canvas generation
            messages=messages,
            # CHANGED: Increased max_tokens to prevent truncation
            max_completion_tokens=2000,
            reasoning_effort="low",
            # temperature=0.1,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        # resp = ollama_client.chat(
        #     model=MODEL_MAIN,
        #     messages=messages,
        #     tools=None,
        #     think="medium",
        #     stream=False,
        #     options={"temperature": 0.3, "top_p": 0.9, "num_predict": 1536},
        # )
        # msg = resp.get("message") if isinstance(resp, dict) else None
        # content = (msg.get("content") if isinstance(msg, dict) else "") or ""
        print(f"Canvas spec from llm: {content}")
        if content:
            if content.strip().startswith("```json"):
                content = content.strip()[7:-3]
            return json.loads(content)
    except Exception as e:
        print(f"Error generating canvas spec: {e}")
        return None
    return None
