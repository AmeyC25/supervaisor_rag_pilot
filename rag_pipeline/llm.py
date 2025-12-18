"""Lightweight LLM helpers (no tool-calling logic)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import MODEL_RESPONSE, MODEL_RESPONSE_BASE_URL
from .providers import get_openai_client, openai_client

logger = logging.getLogger(__name__)


def build_conversation_messages(
    system: str,
    prompt: str,
    conversation_turns: Optional[List[Any]] = None,
    is_summary: bool = False,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
    if is_summary:
        messages.append({"role": "user", "content": prompt})
        return messages
    if conversation_turns:
        for turn in conversation_turns[:-1]:
            if getattr(turn, "role", None) in ("user", "assistant"):
                messages.append({"role": turn.role, "content": getattr(turn, "text", "")})
    messages.append({"role": "user", "content": prompt})
    return messages


def llm_generate(
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 256,
    *,

    is_main_llm: bool = False,
    model_base_url: Optional[str] = None,
    stream_callback: Optional[Callable[[Any], None]] = None,
    conversation_turns: Optional[List[Any]] = None,
    request_id: Optional[str] = None,
    is_summary: bool = False,
    reasoning_effort="low"
) -> Tuple[str, float, float]:
    """Simple streaming generation (text+audio when supported)."""
    t0 = time.perf_counter()
    answer_parts: List[str] = []
    first_token_latency: Optional[float] = None

    target_model = MODEL_RESPONSE if is_main_llm else model
    target_base_url = model_base_url or (MODEL_RESPONSE_BASE_URL if is_main_llm else None)

    client = get_openai_client(target_base_url) or openai_client
    if client is None:
        logger.warning("req_id=%s openai_client unavailable", request_id)
        return "", 0.0, 0.0

    if is_summary:
        # For summaries, we want more concise and focused output
        system += "\nProvide a concise summary without extra commentary."
        messages = build_conversation_messages(system, prompt, conversation_turns, is_summary=True)
    else:
        messages = build_conversation_messages(system, prompt, conversation_turns)

    if is_summary:
        for i in range(3):
            # Retry logic for transient errors
            print(';;;;;'*5)
        print('messages:', messages)
        for i in range(3):
            # Retry logic for transient errors
            print(';;;;;'*5)
    try:
        if model.startswith("gpt-5"):
            stream = client.chat.completions.create(
                model=target_model,
                reasoning_effort = reasoning_effort,
                messages=messages,
                # max_tokens=max_tokens,
                # temperature=(0.2 if is_main_llm else 0.3) ,
                stream=True,
            )
        else:
            stream = client.chat.completions.create(
                model=target_model,
                reasoning_effort = reasoning_effort,
                messages=messages,
                max_tokens=max_tokens,
                temperature=(0.2 if is_main_llm else 0.3) ,
                stream=True,
            )

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = getattr(chunk.choices[0], "delta", None)
            if not delta:
                continue
            content_block = getattr(delta, "content", None)
            audio_obj = getattr(delta, "audio", None)

            if first_token_latency is None and (content_block or audio_obj):
                first_token_latency = time.perf_counter() - t0

            if content_block:
                answer_parts.append(content_block)
                if stream_callback:
                    stream_callback(content_block)

            if audio_obj:
                tr = audio_obj.get("transcript") if isinstance(audio_obj, dict) else getattr(audio_obj, "transcript", None)
                if tr:
                    answer_parts.append(tr)
                    if stream_callback:
                        stream_callback(tr)
                data_b64 = audio_obj.get("data") if isinstance(audio_obj, dict) else getattr(audio_obj, "data", None)
                if data_b64 and stream_callback:
                    stream_callback({"audio": data_b64})
    except Exception as exc:  # pragma: no cover - network failures
        logger.warning("req_id=%s chat.completions failed: %s", request_id, exc)

    answer = "".join(answer_parts).strip()
    total_elapsed = time.perf_counter() - t0
    return answer, total_elapsed, first_token_latency or 0.0


def llm_generate_with_tools(
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 256,
    *,
    is_main_llm: bool = False,
    model_base_url: Optional[str] = None,
    category: str = "general",
    stream_callback: Optional[Callable[[Any], None]] = None,
    enable_tools: bool = False,
    forced_tool_result: Optional[dict] = None,
    conversation_turns: Optional[List[Any]] = None,
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Tuple[str, List[dict], float, float]:
    """Compatibility wrapper: we no longer let the LLM call tools."""
    answer, total_elapsed, first_latency = llm_generate(
        MODEL_RESPONSE if is_main_llm else model,
        system,
        prompt,
        max_tokens=max_tokens,
        is_main_llm=is_main_llm,
        model_base_url=model_base_url,
        stream_callback=stream_callback,
        conversation_turns=conversation_turns,
        request_id=request_id,
    )
    return answer, [], total_elapsed, first_latency


def summarize_text(text: str, budget_tokens: int = 120, *, request_id: Optional[str] = None) -> Tuple[str, float]:
    system = "You are a concise assistant. Summarize the following conversation into key points. 5 lines max."
    prompt = text[:8000]
    summary, elapsed, _ = llm_generate(
        MODEL_RESPONSE,
        system,
        prompt,
        max_tokens=budget_tokens,
        request_id=request_id,
        is_main_llm=False,
        model_base_url=MODEL_RESPONSE_BASE_URL,
    )
    return summary, elapsed


def fast_classify(
    user_query: str,
    conversation_summary: str = "",
    recent_category: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], float]:
    """Simple fast intent/category classifier using the main response model or heuristic fallback."""
    t0 = time.perf_counter()
    system = (
        "Classify the query. Return JSON with keys: category (general|haircare|makeup|skincare|fragrance), "
        "intent (product_inquiry|chitchat), needs_tools (true/false), search_query (string), confidence (0-1). "
        "Do not add any extra text."
    )
    prompt = json.dumps(
        {
            "query": user_query,
            "conversation_summary": conversation_summary,
            "recent_category": recent_category,
        }
    )

    client = get_openai_client(MODEL_RESPONSE_BASE_URL) or openai_client
    target_model = MODEL_RESPONSE

    if client is None:
        needs_tools = any(k in user_query.lower() for k in ["shampoo", "serum", "lipstick", "product", "recommend", "compare"])
        return (
            {
                "category": recent_category or "general",
                "intent": "product_inquiry" if needs_tools else "chitchat",
                "needs_tools": needs_tools,
                "search_query": user_query if needs_tools else "",
                "confidence": 0.5,
                "model_used": "offline_heuristic",
            },
            time.perf_counter() - t0,
        )

    try:
        resp = client.chat.completions.create(
            model=target_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            reasoning_effort="low",
            max_tokens=120,
            temperature=0.0,
        )
        elapsed = time.perf_counter() - t0
        text_out = resp.choices[0].message.content.strip()
        parsed = None
        try:
            parsed = json.loads(text_out)
        except Exception:
            pass
        if isinstance(parsed, dict):
            parsed["model_used"] = target_model
            return parsed, elapsed
    except Exception as exc:
        logger.warning("req_id=%s fast_classify failed: %s", request_id, exc)

    needs_tools = any(k in user_query.lower() for k in ["shampoo", "serum", "lipstick", "product", "recommend", "compare"])
    return (
        {
            "category": recent_category or "general",
            "intent": "product_inquiry" if needs_tools else "chitchat",
            "needs_tools": needs_tools,
            "search_query": user_query if needs_tools else "",
            "confidence": 0.5,
            "model_used": "fallback_heuristic",
        },
        time.perf_counter() - t0,
    )


__all__ = ["llm_generate_with_tools", "llm_generate", "summarize_text", "fast_classify"]
