"""
Python implementation of the CanvasAgent logic for generating UI specifications.
This module translates the logic from the TypeScript canvasAgent.ts file.
"""

import json
from typing import Any, Dict, List, Optional

from .providers import openai_client, run_ollama_chat
from .config import MODEL_CANVAS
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
        if MODEL_CANVAS.startswith("gpt-4") or MODEL_CANVAS.startswith("gpt-5"):
            response = openai_client.chat.completions.create(
                model=MODEL_CANVAS,
                messages=messages,
                max_completion_tokens=2000,
                reasoning_effort="low",
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
        else:
            content = run_ollama_chat(
                model=MODEL_CANVAS,
                messages=messages,
                temperature=0.1,
                num_predict=2000,
                timeout=10.0,
            )
        if content:
            if content.strip().startswith("```json"):
                content = content.strip()[7:-3]
            return json.loads(content)
    except Exception as e:
        print(f"Error generating canvas spec: {e}")
        return None
    return None
