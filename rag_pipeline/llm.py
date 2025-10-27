"""LLM generation utilities with *new* tool calling support (tools/tool_calls) + audio streaming for ALL final responses."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import MODEL_SMALL, MODEL_AUDIO, model_config
from .providers import openai_client
from .tools import tool_executor, tool_registry

logger = logging.getLogger(__name__)


def build_conversation_messages(
    system: str,
    prompt: str,
    conversation_turns: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """Build OpenAI chat-style messages for compatibility with chat.completions and tool probe."""
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]

    if conversation_turns:
        for turn in conversation_turns[:-1]:  # Exclude the last turn (current query)
            if getattr(turn, "role", None) in ("user", "assistant"):
                messages.append({"role": turn.role, "content": getattr(turn, "text", "")})

    messages.append({"role": "user", "content": prompt})
    return messages


def _functions_to_tools(functions):
    if not functions:
        return None
    return [{"type": "function", "function": f} for f in functions]


def _maybe_json(s: Optional[str]):
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _message_stats(messages: List[Dict[str, Any]]) -> Tuple[int, int]:
    """Return (payload_bytes, content_chars) for debugging/logging."""
    payload_bytes = 0
    try:
        payload_bytes = len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
    except Exception:
        payload_bytes = sum(len(str(m)) for m in messages)

    content_chars = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            content_chars += len(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        content_chars += len(text)
    return payload_bytes, content_chars


def llm_generate_with_tools(
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 256,
    *,
    is_main_llm: bool = False,  # ignored for final gen; audio model always used
    category: str = "general",
    stream_callback: Optional[Callable[[Any], None]] = None,  # str tokens or {"audio": base64}
    enable_tools: bool = True,
    forced_tool_result: Optional[dict] = None,
    conversation_turns: Optional[List[Any]] = None,
    request_id: Optional[str] = None,
) -> Tuple[str, List[dict], float, float]:
    """
    Final response ALWAYS streams from MODEL_AUDIO (bimodal: text+audio, pcm16).
    stream_callback receives interleaved str tokens and {"audio": "<base64 pcm16>"}.
    Returns: (final_text, tool_results, total_elapsed_s, first_token_latency_s)
    """
    t0 = time.perf_counter()
    actual_model = model_config.get_main_model() if is_main_llm else model
    tool_results: List[dict] = []
    first_token_latency: Optional[float] = None

    # ---------- Bimodal streaming (Chat Completions + audio) ----------
    def _stream_bimodal_from_audio_model(messages: List[Dict[str, Any]]) -> str:
        """
        Calls MODEL_AUDIO once with stream=True and modalities=["text","audio"] (pcm16).
        Streams BOTH text & audio via stream_callback.
        Returns final accumulated text (from audio transcripts and/or text content).
        """
        nonlocal first_token_latency
        final_text_parts: List[str] = []
        try:
            if openai_client is None:
                logger.debug("Audio streaming skipped: OpenAI client unavailable.")
                return ""

            logger.info("req_id=%s starting audio+bimodal stream model=%s", request_id, MODEL_AUDIO)

            stream = openai_client.chat.completions.create(
                model=MODEL_AUDIO,
                messages=messages,
                modalities=["text", "audio"],
                audio={"voice": "alloy", "format": "pcm16"},  # streaming requires pcm16 (not wav)
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.9,
                stream=True,
            )

            seen_any_delta = False
            for chunk in stream:
                choice = chunk.choices[0]
                delta = getattr(choice, "delta", None)
                if not delta:
                    continue

                # First delta (text or audio) -> TTFT
                has_text_delta = getattr(delta, "content", None)
                has_audio_delta = getattr(delta, "audio", None)

                if not seen_any_delta and (has_text_delta or has_audio_delta):
                    seen_any_delta = True
                    if first_token_latency is None:
                        first_token_latency = time.perf_counter() - t0

                # 1) Text content (sometimes present)
                if has_text_delta:
                    content_block = delta.content
                    if isinstance(content_block, list):
                        for item in content_block:
                            text = getattr(item, "text", None)
                            if text:
                                final_text_parts.append(text)
                                if stream_callback:
                                    stream_callback(text)
                    elif isinstance(content_block, str):
                        final_text_parts.append(content_block)
                        if stream_callback:
                            stream_callback(content_block)

                # 2) Audio dict (SDK 2.6.1 shape is a dict)
                audio_obj = getattr(delta, "audio", None)
                if isinstance(audio_obj, dict):
                    # transcript tokens -> treat as text tokens
                    tr = audio_obj.get("transcript")
                    if tr:
                        final_text_parts.append(tr)
                        if stream_callback:
                            stream_callback(tr)
                    # pcm16 base64 data -> forward to caller
                    data_b64 = audio_obj.get("data")
                    if data_b64 and stream_callback:
                        stream_callback({"audio": data_b64})

                # 3) Fallback: class-like audio object (future SDKs)
                elif audio_obj is not None:
                    tr = getattr(audio_obj, "transcript", None)
                    if tr:
                        final_text_parts.append(tr)
                        if stream_callback:
                            stream_callback(tr)
                    data_b64 = getattr(audio_obj, "data", None)
                    if data_b64 and stream_callback:
                        stream_callback({"audio": data_b64})

            return "".join(final_text_parts).strip()

        except Exception as e:
            logger.warning("Audio+bimodal stream failed: %s", e)
            return "".join(
                part if isinstance(part, str) else str(part) for part in final_text_parts
            ).strip()

        final_text = "".join(
            part if isinstance(part, str) else str(part) for part in final_text_parts
        ).strip()

        if not final_text:
            try:
                logger.debug("Audio stream produced no transcript; falling back to text-only completion.")
                fallback_resp = openai_client.chat.completions.create(
                    model=model_config.get_main_model(),
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0.3,
                    stream=False,
                )
                fallback_content = fallback_resp.choices[0].message.content
                if fallback_content:
                    final_text = fallback_content.strip()
                    if stream_callback:
                        stream_callback(final_text)
            except Exception as fallback_exc:
                logger.warning("Fallback text completion failed: %s", fallback_exc)
                final_text = ""

        return final_text

    try:
        available_tools = tool_registry.get_tools_for_category(category) if enable_tools else []
        functions = tool_registry.get_openai_functions() if (enable_tools and available_tools) else None
        tools_schema = _functions_to_tools(functions) if (enable_tools and functions) else None

        base_messages = build_conversation_messages(system, prompt, conversation_turns)

        # ----- forced tool branch (rare) -----
        if forced_tool_result is not None:
            tool_results.append(forced_tool_result)
            tool_name = forced_tool_result.get("tool_name", "product_knowledge_base_retriever")
            fake_call_id = "tc-forced-1"
            running = base_messages + [
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": fake_call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps({"query": "cached_context"})},
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": fake_call_id,
                    "name": tool_name,
                    "content": json.dumps(forced_tool_result),
                },
            ]

            payload_bytes, content_chars = _message_stats(running)
            full_text = _stream_bimodal_from_audio_model(running)
            stage = "forced(model_audio)"
            model_used = MODEL_AUDIO

            total_elapsed = time.perf_counter() - t0
            logger.info(
                "req_id=%s llm_call stage=%s model=%s enable_tools=%s tool_results=%d first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
                request_id,
                stage,
                model_used,
                enable_tools,
                len(tool_results),
                (first_token_latency or 0.0) * 1000,
                total_elapsed * 1000,
                payload_bytes,
                content_chars,
            )
            return full_text, tool_results, total_elapsed, first_token_latency or total_elapsed

        # ----- tool probe + execution -----
        executed: List[dict] = []
        msg: Optional[Dict[str, Any]] = None

        if tools_schema:
            payload_bytes, content_chars = _message_stats(base_messages)
            probe_start = time.perf_counter()
            resp = openai_client.chat.completions.create(
                model=actual_model,  # probe with your usual text model
                messages=base_messages,
                max_tokens=max_tokens,
                temperature=0.0,
                tools=tools_schema,
                tool_choice="required",
                stream=False,
            )
            probe_ms = (time.perf_counter() - probe_start) * 1000
            usage = getattr(resp, "usage", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            logger.info(
                "req_id=%s llm_call stage=tool_probe model=%s enable_tools=%s duration_ms=%.1f payload_bytes=%d content_chars=%d prompt_tokens=%s completion_tokens=%s",
                request_id,
                actual_model,
                enable_tools,
                probe_ms,
                payload_bytes,
                content_chars,
                prompt_tokens,
                completion_tokens,
            )

            raw_msg = resp.choices[0].message
            msg = {"role": raw_msg.role, "tool_calls": getattr(raw_msg, "tool_calls", None)}

            tool_calls = getattr(raw_msg, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    name = tc.function.name
                    args = _maybe_json(tc.function.arguments) or {}
                    impl = tool_registry.get_tool(name)
                    result = tool_executor.execute_tool(impl, args)
                    executed.append({"id": tc.id, "name": name, "result": result})

            # Fallback: pseudo tool call encoded in content
            if not executed and isinstance(getattr(raw_msg, "content", None), str):
                pseudo = _maybe_json(raw_msg.content)
                if pseudo and tools_schema:
                    chosen_name = pseudo.get("name") or tools_schema[0]["function"]["name"]
                    impl = tool_registry.get_tool(chosen_name)
                    args = pseudo.get("arguments", {})
                    result = tool_executor.execute_tool(impl, args)
                    executed.append({"id": "tc-fallback-1", "name": chosen_name, "result": result})
                    msg = {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": executed[0]["id"],
                            "type": "function",
                            "function": {"name": chosen_name, "arguments": json.dumps(args)},
                        }],
                    }

        # ----- no tools used -> final stream (AUDIO MODEL) -----
        if not executed:
            payload_bytes, content_chars = _message_stats(base_messages)
            full_text = _stream_bimodal_from_audio_model(base_messages)
            stage = "direct(model_audio)"
            model_used = MODEL_AUDIO

            total_elapsed = time.perf_counter() - t0
            logger.info(
                "req_id=%s llm_call stage=%s model=%s enable_tools=%s tool_results=0 first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
                request_id,
                stage,
                model_used,
                enable_tools,
                (first_token_latency or 0.0) * 1000,
                total_elapsed * 1000,
                payload_bytes,
                content_chars,
            )
            return full_text, [], total_elapsed, first_token_latency or total_elapsed

        # ----- tools used -> append tool results and stream final (AUDIO MODEL) -----
        running = base_messages[:]
        if msg:
            running.append(msg)
        for item in executed:
            running.append(
                {
                    "role": "tool",
                    "tool_call_id": item["id"],
                    "name": item["name"],
                    "content": json.dumps(item["result"]),
                }
            )

        payload_bytes, content_chars = _message_stats(running)
        full_text = _stream_bimodal_from_audio_model(running)
        stage = "tool_response(model_audio)"
        model_used = MODEL_AUDIO

        tool_results = [{"tool_name": x["name"], "result": x["result"]} for x in executed]
        total_elapsed = time.perf_counter() - t0
        logger.info(
            "req_id=%s llm_call stage=%s model=%s enable_tools=%s tool_results=%d first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
            request_id,
            stage,
            model_used,
            enable_tools,
            len(tool_results),
            (first_token_latency or 0.0) * 1000,
            total_elapsed * 1000,
            payload_bytes,
            content_chars,
        )
        return full_text, tool_results, total_elapsed, first_token_latency or total_elapsed

    except Exception as exc:
        logger.exception("❌ OpenAI API Error (%s): %s", actual_model, exc)
        return (
            "I’m having trouble right now. Please try again.",
            [],
            time.perf_counter() - t0,
            0.0,
        )


def llm_generate(
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 256,
    *,
    is_main_llm: bool = False,  # ignored for final gen; audio model always used
    stream_callback: Optional[Callable[[Any], None]] = None,
    conversation_turns: Optional[List[Any]] = None,
    request_id: Optional[str] = None,
) -> Tuple[str, float, float]:
    """
    Wrapper for simple calls.
    Final stream ALWAYS comes from MODEL_AUDIO (bimodal: text+audio).
    """
    answer, _, total_elapsed, first_token_latency = llm_generate_with_tools(
        model,
        system,
        prompt,
        max_tokens=max_tokens,
        is_main_llm=is_main_llm,
        stream_callback=stream_callback,
        conversation_turns=conversation_turns,
        request_id=request_id,
        enable_tools=False,
    )
    return answer, total_elapsed, first_token_latency


def summarize_text(text: str, budget_tokens: int = 120, *, request_id: Optional[str] = None) -> Tuple[str, float]:
    """Generate a compact summary (still returns text; final gen uses audio model for consistency)."""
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


__all__ = ["llm_generate_with_tools", "llm_generate", "summarize_text"]
