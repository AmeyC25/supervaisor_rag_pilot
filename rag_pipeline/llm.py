"""Lightweight LLM helpers (no tool-calling logic)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import (
    MODEL_AUDIO,
    MODEL_SMALL,
    MODEL_FAST_CLASSIFIER,
    MODEL_TOOL,
)
from .providers import openai_client, run_ollama_chat, run_ollama_chat_stream

logger = logging.getLogger(__name__)


def build_conversation_messages(
    system: str,
    prompt: str,
    conversation_turns: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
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
    stream_callback: Optional[Callable[[Any], None]] = None,
    conversation_turns: Optional[List[Any]] = None,
    request_id: Optional[str] = None,
    use_ollama: bool = True,
) -> Tuple[str, float, float]:
    """Simple streaming generation (text+audio when supported)."""
    t0 = time.perf_counter()
    answer_parts: List[str] = []
    first_token_latency: Optional[float] = None

    # If using Ollama (gpt-oss*) or OpenAI is unavailable, stream directly from Ollama
    if use_ollama or openai_client is None:
        messages = build_conversation_messages(system, prompt, conversation_turns)
        for delta in run_ollama_chat_stream(
            model,
            messages,
            temperature=0.2 if is_main_llm else 0.3,
            num_predict=512,
            timeout=12.0,
        ):
            if not delta:
                continue
            if first_token_latency is None:
                first_token_latency = time.perf_counter() - t0
            answer_parts.append(delta)
            if stream_callback:
                stream_callback(delta)
        total_elapsed = time.perf_counter() - t0
        return "".join(answer_parts).strip(), total_elapsed, first_token_latency or total_elapsed

    if openai_client is None:
        logger.warning("req_id=%s openai_client unavailable", request_id)
        return "", 0.0, 0.0

    messages = build_conversation_messages(system, prompt, conversation_turns)

    stream = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        modalities=["text", "audio"],
        audio={"voice": "alloy", "format": "pcm16"},
        max_tokens=max_tokens,
        temperature=0.3,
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
        MODEL_AUDIO if is_main_llm else model,
        system,
        prompt,
        max_tokens=max_tokens,
        is_main_llm=is_main_llm,
        stream_callback=stream_callback,
        conversation_turns=conversation_turns,
        request_id=request_id,
    )
    return answer, [], total_elapsed, first_latency


def summarize_text(text: str, budget_tokens: int = 120, *, request_id: Optional[str] = None) -> Tuple[str, float]:
    system = "You are a concise assistant. Summarize the following conversation into key points. 5 lines max."
    prompt = text[:8000]
    summary, elapsed, _ = llm_generate(
        MODEL_SMALL,
        system,
        prompt,
        max_tokens=budget_tokens,
        request_id=request_id,
        is_main_llm=False,
    )
    return summary, elapsed


def fast_classify(
    user_query: str,
    conversation_summary: str = "",
    recent_category: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], float]:
    """Simple fast intent/category classifier using MODEL_FAST_CLASSIFIER (OpenAI) or heuristic fallback."""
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

    if openai_client is None:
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
        resp = openai_client.chat.completions.create(
            model=MODEL_FAST_CLASSIFIER,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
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
            parsed["model_used"] = MODEL_FAST_CLASSIFIER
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
