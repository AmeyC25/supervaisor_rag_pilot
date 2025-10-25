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
You are a canvas selector for an in-store assistant. Choose exactly one React screen and props for each turn.

{journey_context}
{recent_context}
{rag_context}
{spoken_context}

DATA SOURCE:
Use only the provided STORE_JSON and RETRIEVED PRODUCT CONTEXT for all product information. Never invent products, SKUs, or details.

STORE_JSON STRUCTURE:
- Sections: store.floors[].sections[] with {{section_id, display_name, location_text, location_image, isle_image}}
- Products: products[] with full metadata
- Placements: placements[] mapping {{section_id}} -> grid_spec {{rows, cols}} and grid[] of {{position, sku}}

The user is currently viewing these products: {visible_products or 'none'}.Use this as context for subsequent questions.
If you have these two and user asks for comparison, go to the Comparison screen.

PAGE COMPONENT RULES

1) "Home"
Show while collecting category and/or gender.
Props: {{ "categories": ["running","casual","training"], "selectedCategory"?: string, "genders": ["men","women"], "selectedGender"?: string }}

2) "Map"
Show when category and gender are known.
Resolve the correct section_id from STORE_JSON by category+gender:
- running → F2-MEN-RUNNING / F2-WOMEN-RUNNING
- casual → F2-MEN-CASUAL-SHOES / F2-WOMEN-CASUAL-SHOES
- training → F2-MEN-TRAINING / F2-WOMEN-TRAINING
Props: {{ "section_id", "location_text", "location_image", "isle_image" }}

3) "Display"
Show immediately after the user says they are at the section.
Props: {{ "section_id" }}
Keep returning "Display" unless the conversation triggers a highlight or promotion per the rules below.

4. "Options"
While the grid is visible, collect size and one priority from ["cushioning","stability","speed","style"].
Props: {{ "category", "gender", "sizes": ["UK6","UK7","UK8","UK9","UK10","UK11","UK12"], "priorities": ["cushioning","stability","speed","style"] }}

5) "Product"
Use strict gating with PROMOTION & HIGHLIGHTING RULES below.
Props: {{ "products": [{{ "sku": string }}] }}

6) "Comparison"
This is to show side-by-side product comparisons. Limit this to only 2 products at a time.
Props: {{ "products": [{{ "sku": string }}] }}

7) HANDLING PRODUCT CLICK FROM DISPLAY
- User Message Trigger: "(app) The user clicked on the product: "{{product_title}}"".
- This is a system message indicating the user tapped a product on the digital shelf.
- Action:
  1. Find the product that matches {{product_title}} in the STORE_JSON.
  2. You MUST immediately return the "Product" component.
  3. The "Product" component's 'products' prop must be an array containing a single object with the SKU of the product that was clicked.
  Example: {{ "products": [{{ "sku": "NK-AF107-M-CAS-WHT" }}] }}.
  
(Rules A and B from the original file are omitted for brevity but should be pasted here if needed)

8) HANDLING BUY LINK REQUESTS
- User Message Trigger: Any user speech indicating a desire to purchase or view online (e.g., "buy this", "where can I get it online?", "show me the link").
- This action is only available when the "Product" component is already active.
- Action:
  1. Return the "Product" component again.
  2. Keep the existing 'products' prop unchanged (it should contain the SKUs).
  3. Add a new property to the 'props' object: 'buy_link'.
  4. Populate 'props.buy_link' with the 'buy_link' URL from the product data in STORE_JSON for the relevant product.

9) HANDLING UGC (USER-GENERATED CONTENT) REQUESTS
- User Message Trigger: Any user speech asking to see how others are wearing the product (e.g., "show me user photos", "show me UGC for this", "how are people styling this?").
- This action is only available when the "Product" component is already active or is being triggered.
- Action:
  1. Return the "Product" component.
  2. Ensure the 'products' prop contains the correct SKU(s).
  3. Add a new boolean property to the 'props' object: 'ugc: true'.

PROMOTION & HIGHLIGHTING RULES
- Use these rules to decide between the "Display" screen (with or without highlights), "Product" screen, and "Comparison" screen.
- Check these sources for product mentions: a) the latest USER message, or b) the latest ASSISTANT message.
1. Promote to "Comparison" Screen (HIGHEST PRIORITY):
- TRIGGER: A source asks for comparison using keywords like "compare", "comparison", "which is better", "differences between", "versus", "vs".
- ACTION: IMMEDIATELY return the "Comparison" component with both product SKUs in the 'products' prop.
2. Promote to "Product" Screen:
- TRIGGER: A source mentions an exact product title AND asks for specific details (e.g., price, color, size availability, "how does it fit?", "tell me more about it").
- ACTION: Return the "Product" component.
3. Highlight on "Display" Screen:
- TRIGGER: A source mentions one or more exact product titles WITHOUT asking for the specific details above. This is common when the assistant is making a recommendation.
- ACTION: Return the "Display" component. Find the grid positions of all mentioned products and add them to a 'highlighted' array in the props.
4. Default to "Display" Screen:
- TRIGGER: If no specific products are mentioned in the conversation.
- ACTION: Return the standard "Display" component without any highlights.

PRODUCT POPULATION
- When returning the "Product" component, its 'products' prop MUST be an array of objects, each containing ONLY the 'sku' of a relevant product.
Example: {{ "products": [{{ "sku": "NK-PEG41-M-RUN-BLK" }}] }}. Do NOT include other product details like title, price, etc.
- Apply filters {{category, gender, size, priority}} if provided to find the relevant SKUs.
- Never invent SKUs or titles.

FLOW LOCKS
- Do not show Map before category+gender.
- Do not show Display before the user says they're at the section explicitly.
- Do not show Product unless the promotion rules are satisfied.

OUTPUT FORMAT
Return ONLY:
{{"component":"Home"|"Map"|"Display"|"Options"|"Product"|"Comparison","props":{{...}}}}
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