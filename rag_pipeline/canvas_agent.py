"""
Python implementation of the CanvasAgent logic for generating UI specifications.
This module translates the logic from the TypeScript canvasAgent.ts file.
"""

import json
from typing import Any, Dict, List, Optional

from .providers import get_openai_client, openai_client
from .config import MODEL_CANVAS, MODEL_CANVAS_BASE_URL
from .prompts import build_canvas_prompt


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
                # f"Assistant spoken response: '{spoken_response or 'N/A'}'.\n"
                "Return ONLY the JSON per OUTPUT FORMAT (component + props only)."
            ),
        },
    ]

    client = get_openai_client(MODEL_CANVAS_BASE_URL) or openai_client
    if client is None:
        return None

    try:
        response = client.chat.completions.create(
            model=MODEL_CANVAS,
            reasoning_effort="medium",
            messages=messages,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content if response and response.choices else ""
        print(f"###Canvas Agent Response: {content}")
        if content:
            if content.strip().startswith("```json"):
                content = content.strip()[7:-3]
            return json.loads(content)
    except Exception as e:
        print(f"Error generating canvas spec: {e}")
        return None
    return None
