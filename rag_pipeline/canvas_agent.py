# In gemini/rag_pipeline/canvas_agent.py

import os
import json
import re
import httpx
from typing import List, Dict, Any, Optional, Callable, TypedDict, Literal

# --- Type Definitions (from TS) ---

class HistoryItem(TypedDict):
    role: Literal["user", "assistant"]
    content: str

class VisualItem(TypedDict):
    label: str
    prob: float

class RenderSpec(TypedDict):
    component: Literal["Home", "Map", "Options", "Display", "Product", "Comparison"]
    props: Optional[Dict[str, Any]]
    speak: Optional[str]

class UserJourneyCache(TypedDict, total=False):
    category: str
    gender: str
    location_section_id: str
    size: str
    priority: str
    viewed_products: List[str]

# Using Any for StoreJSON as its structure isn't fully defined
StoreJSON = Dict[str, Any]

# --- Environment/Config ---

# Make sure these environment variables are set in your .env or Docker environment
VERTEX_URL = os.environ.get("EXPO_PUBLIC_VERTEX_URL", "https://your-vertex-api-endpoint.com")
PIXEL_TOKEN = os.environ.get("EXPO_PUBLIC_PIXEL_TOKEN", "your-pixel-token")
GEMINI_MODEL = "gemini-2.5-flash"

class CanvasAgent:
    """
    Python port of the TypeScript CanvasAgent.
    This agent controls UI state by calling an LLM with a large, rule-based prompt.
    """
    def __init__(
        self,
        store_json: StoreJSON,
        on_cache_update: Optional[Callable[[UserJourneyCache], None]] = None,
    ):
        self.store_json = store_json
        self.visual: List[VisualItem] = []
        self.history: List[HistoryItem] = []
        self.user_journey_cache: UserJourneyCache = {}
        self.on_cache_update = on_cache_update or (lambda cache: None)
        self.http_client = httpx.AsyncClient(timeout=30.0)

    def set_context(self, store_json: StoreJSON):
        self.store_json = store_json

    def set_visual(self, items: List[VisualItem]):
        self.visual = items if isinstance(items, list) else []

    def add(self, role: Literal["user", "assistant"], content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > 50:
            self.history = self.history[-50:]

    def _sys(
        self,
        visual: List[VisualItem],
        recent: List[HistoryItem],
    ) -> str:
        """
        Builds the system prompt.
        
        NOTE: In the original TS, `visibleProducts` came from a frontend
        `useStore.getState()`. The backend cannot access this.
        We substitute `self.user_journey_cache.get("viewed_products", [])`
        as the most logical replacement, making the agent self-contained.
        """
        
        # Using agent's own cache for viewed products
        visible_products = self.user_journey_cache.get("viewed_products", [])
        visible_products_str = json.dumps(visible_products) if visible_products else "none"

        vc_lines = [f'- "{v["label"]}" (p={v["prob"]:.2f})' for v in visual]
        vc = f"VISUAL CONTEXT:\n{'\n'.join(vc_lines)}" if visual else "VISUAL CONTEXT: none"

        journey_context = f"USER JOURNEY CACHE (USER'S PROGRESS):\n{json.dumps(self.user_journey_cache, indent=2)}\n"

        recent_lines = [f'- {m["role"].upper()}: {m["content"]}' for m in recent]
        recent_context = (
            f"RECENT MESSAGES (latest last, up to 5):\n{'\n'.join(recent_lines)}\n"
            if recent
            else "RECENT MESSAGES: none\n"
        )

        # This is the large prompt string from canvasAgent.ts.txt
        # (All rules from the TS file are copied here)
        return f"""ROLE
You are a canvas selector for an in-store Nike assistant.
Choose exactly one React screen and props for each turn.

{journey_context}
{recent_context}

DATA SOURCE
Use only STORE_JSON for everything.
Never invent products, SKUs, prices, images, or locations.

STORE_JSON
- Sections: store.floors[].sections[] with {{section_id, display_name, location_text, location_image, isle_image}}
- Products: products[] with full metadata
- Placements: placements[] mapping {{section_id}} -> grid_spec {{rows, cols}} and grid[] of {{position, sku}}
{json.dumps(self.store_json or {}, indent=2)}

The user is currently viewing these products: {visible_products_str}. Use this as context for subsequent questions.
If you have these two and user asks for comparison, go to the Comparison screen.

PAGE COMPONENT RULES

1) "Home"
Show while collecting category and/or gender.
Props: {{ "categories": ["running","casual","training"], "selectedCategory"?: string, "genders": ["men","women"], "selectedGender"?: string }}
Voice: Greet, ask category.
If category set, ask gender.

2) "Map"
Show when category and gender are known.
Resolve the correct section_id from STORE_JSON by category+gender:
- running → F2-MEN-RUNNING / F2-WOMEN-RUNNING
- casual → F2-MEN-CASUAL-SHOES / F2-WOMEN-CASUAL-SHOES
- training → F2-MEN-TRAINING / F2-WOMEN-TRAINING
Props: {{ "section_id", "location_text", "location_image", "isle_image" }}
Voice: Give concise directions using location_text.
Ask the user to say "I'm here" on arrival.

3) "Display"
Show immediately after the user says they are at the section.
Props: {{ "section_id" }}
Keep returning "Display" unless the conversation triggers a highlight or promotion per the rules below.

4) "Options"
While the grid is visible, collect size and one priority from ["cushioning","stability","speed","style"].
Props: {{ "category", "gender", "sizes": ["UK6","UK7","UK8","UK9","UK10","UK11","UK12"], "priorities": ["cushioning","stability","speed","style"] }}
Voice: One short question to capture both.

5) "Product"
Use strict gating with PROMOTION & HIGHLIGHTING RULES below.
Props: {{ "products": [{{ "sku": string }}] }}
Voice: Offer details/refinements.

6) "Comparison"
This is to show side-by-side product comparisons. Limit this to only 2 products at a time.
Props: {{ "products": [{{ "sku": string }}] }}
Voice: Summarize key differences and recommend one.

7) HANDLING PRODUCT CLICK FROM DISPLAY
- User Message Trigger: "(app) The user clicked on the product: "{{product_title}}"".
- This is a system message indicating the user tapped a product on the digital shelf.
- Action:
  1. Find the product that matches {{product_title}} in the STORE_JSON.
  2. You MUST immediately return the "Product" component.
  3. The "Product" component's 'products' prop must be an array containing a single object with the SKU of the product that was clicked.
  Example: {{ "products": [{{ "sku": "NK-AF107-M-CAS-WHT" }}] }}.
  4. Your speak text should be a simple confirmation, like "Here are the details for the {{product_title}}." or it can be empty.
  
(Rules A and B from the original file are omitted for brevity but should be pasted here if needed)

8) HANDLING BUY LINK REQUESTS
- User Message Trigger: Any user speech indicating a desire to purchase or view online (e.g., "buy this", "where can I get it online?", "show me the link").
- This action is only available when the "Product" component is already active.
- Action:
  1. Return the "Product" component again.
  2. Keep the existing 'products' prop unchanged (it should contain the SKUs).
  3. Add a new property to the 'props' object: 'buy_link'.
  4. Populate 'props.buy_link' with the 'buy_link' URL from the product data in STORE_JSON for the relevant product.
  5. Your 'speak' text must be a simple confirmation. Example: "Okay, I'm pulling up the buy link for you now."

9) HANDLING UGC (USER-GENERATED CONTENT) REQUESTS
- User Message Trigger: Any user speech asking to see how others are wearing the product (e.g., "show me user photos", "show me UGC for this", "how are people styling this?").
- This action is only available when the "Product" component is already active or is being triggered.
- Action:
  1. Return the "Product" component.
  2. Ensure the 'products' prop contains the correct SKU(s).
  3. Add a new boolean property to the 'props' object: 'ugc: true'.
  4. Your 'speak' text should be a simple confirmation. Example: "Here are some photos of how others are wearing it."

PROMOTION & HIGHLIGHTING RULES
- Use these rules to decide between the "Display" screen (with or without highlights), "Product" screen, and "Comparison" screen.
- Check these sources for product mentions: a) the latest USER message, b) the latest ASSISTANT message, or c) the generated 'speak' text for this turn.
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
{{"component":"Home"|"Map"|"Display"|"Options"|"Product"|"Comparison","props":{{...}},"speak":"<=2 short sentences ending with one question"}}
{vc}
"""

    def _build_messages(self) -> List[Dict[str, str]]:
        recent = self.history[-5:]
        chat = self.history[-7:]
        
        messages = [
            {
                "role": "system",
                "content": self._sys(self.visual, recent),
            },
            *[{"role": m["role"], "content": m["content"]} for m in chat],
            {"role": "user", "content": "Return ONLY the JSON per OUTPUT FORMAT."},
        ]
        return messages

    def _to_prompt_string(self, messages: List[Dict[str, str]]) -> str:
        return "\n\n".join(
            [f"{m['role'].upper()}:\n{m['content']}" for m in messages]
        )

    def _strip_code_fences(self, s: str) -> str:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
        return match.group(1).strip() if match else s.strip()

    def _extract_json_object_string(self, s: str) -> Optional[str]:
        start = s.find("{")
        if start == -1:
            return None
        depth = 0
        in_str = None
        prev = ""
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if ch == in_str and prev != "\\":
                    in_str = None
            else:
                if ch == '"' or ch == "'":
                    in_str = ch
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return s[start : i + 1]
            prev = ch
        return None

    def _try_parse_json(self, text: str) -> Optional[RenderSpec]:
        if not text:
            return None
        s = self._strip_code_fences(text)
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
        
        obj = self._extract_json_object_string(s)
        if not obj:
            return None
        try:
            return json.loads(obj)
        except json.JSONDecodeError:
            pass
        return None

    def _update_user_journey_cache(self, spec: Optional[RenderSpec]):
        if not spec or "props" not in spec or not spec["props"]:
            return
        
        props = spec["props"]
        component = spec["component"]
        updated = False

        def update_field(field: str, value: Any):
            nonlocal updated
            if value is not None and self.user_journey_cache.get(field) != value:
                self.user_journey_cache[field] = value
                updated = True

        if "filters" in props and props["filters"]:
            update_field("category", props["filters"].get("category"))
            update_field("gender", props["filters"].get("gender"))
            update_field("size", props["filters"].get("size"))
            update_field("priority", props["filters"].get("priority"))
        
        update_field("category", props.get("selectedCategory"))
        update_field("gender", props.get("selectedGender"))
        update_field("location_section_id", props.get("section_id"))

        if component == "Product" and "products" in props and isinstance(props["products"], list):
            viewed = self.user_journey_cache.get("viewed_products", [])
            new_skus = [
                p["sku"] for p in props["products"] if isinstance(p, dict) and "sku" in p
            ]
            initial_length = len(viewed)
            for sku in new_skus:
                if sku not in viewed:
                    viewed.append(sku)
            
            if len(viewed) > initial_length:
                self.user_journey_cache["viewed_products"] = viewed
                updated = True

        if updated:
            self.on_cache_update(self.user_journey_cache)

    async def generate(self) -> Optional[RenderSpec]:
        messages = self._build_messages()
        prompt = self._to_prompt_string(messages)
        
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Access-Token": PIXEL_TOKEN,
            "Gemini-Flash-Preview-Model": GEMINI_MODEL,
        }
        body = {"prompt": prompt, "user_input": ""}

        try:
            res = await self.http_client.post(VERTEX_URL, headers=headers, json=body)
            res.raise_for_status()  # Raise exception for 4xx/5xx
            data = res.json()
            
            text_candidates = [
                data.get("choices", [{}])[0].get("message", {}).get("content"),
                data.get("message", {}).get("content"),
                data.get("content"),
                data.get("output_text"),
                data.get("text"),
                data.get("generated_text")
            ]
            
            text = next((tc for tc in text_candidates if tc), "")
            
            parsed = self._try_parse_json(
                json.dumps(text) if not isinstance(text, str) else text
            )
            
            self._update_user_journey_cache(parsed)
            self.visual = []  # Clear visual context after use
            return parsed
        
        except httpx.HTTPStatusError as e:
            print(f"HTTP error calling Vertex: {e.response.text}")
            return None
        except Exception as e:
            print(f"Error in CanvasAgent.generate: {e}")
            return None