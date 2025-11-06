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
    def _stream_bimodal_from_audio_model(
        messages: List[Dict[str, Any]],
        *,
        max_tokens: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
    ) -> Tuple[str, Optional[float], List[Dict[str, Any]]]:
        """
        Calls MODEL_AUDIO once with stream=True and modalities=["text","audio"] (pcm16).
        Streams BOTH text & audio via stream_callback.
        Returns final accumulated text plus any tool calls emitted during the stream.
        """
        nonlocal first_token_latency
        final_text_parts: List[str] = []
        collected_calls: Dict[int, Dict[str, Any]] = {}
        try:
            if openai_client is None:
                logger.debug("Audio streaming skipped: OpenAI client unavailable.")
                return "", None, []

            logger.info("req_id=%s starting audio+bimodal stream model=%s", request_id, MODEL_AUDIO)

            stream = openai_client.chat.completions.create(
                model=MODEL_AUDIO,
                messages=messages,
                modalities=["text", "audio"],
                audio={"voice": "alloy", "format": "pcm16"},
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.9,
                stream=True,
                tools=tools,
                tool_choice=tool_choice,
            )

            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = getattr(choice, "delta", None)
                if not delta:
                    continue

                content_block = getattr(delta, "content", None)
                audio_obj = getattr(delta, "audio", None)
                tool_calls_delta = getattr(delta, "tool_calls", None)

                if first_token_latency is None and (content_block or audio_obj):
                    first_token_latency = time.perf_counter() - t0

                # 1) Text content (may be list of chunks)
                if content_block:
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
                if isinstance(audio_obj, dict):
                    tr = audio_obj.get("transcript")
                    if tr:
                        final_text_parts.append(tr)
                        if stream_callback:
                            stream_callback(tr)
                    data_b64 = audio_obj.get("data")
                    if data_b64 and stream_callback:
                        stream_callback({"audio": data_b64})
                elif audio_obj is not None:
                    tr = getattr(audio_obj, "transcript", None)
                    if tr:
                        final_text_parts.append(tr)
                        if stream_callback:
                            stream_callback(tr)
                    data_b64 = getattr(audio_obj, "data", None)
                    if data_b64 and stream_callback:
                        stream_callback({"audio": data_b64})

                # 3) Tool calls (arguments stream in chunks)
                if tool_calls_delta:
                    for call in tool_calls_delta:
                        idx = getattr(call, "index", 0)
                        entry = collected_calls.setdefault(
                            idx, {"id": None, "name": None, "arguments": ""}
                        )
                        if getattr(call, "id", None):
                            entry["id"] = call.id
                        function = getattr(call, "function", None)
                        if function:
                            if getattr(function, "name", None):
                                entry["name"] = function.name
                            if getattr(function, "arguments", None):
                                entry["arguments"] += function.arguments

            final_text = "".join(
                part if isinstance(part, str) else str(part) for part in final_text_parts
            ).strip()

            # Fallback text completion if audio stream produced nothing
            if not final_text:
                try:
                    logger.debug(
                        "Audio stream produced no transcript; falling back to text-only completion."
                    )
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
                        if first_token_latency is None:
                            first_token_latency = time.perf_counter() - t0
                except Exception as fallback_exc:
                    logger.warning("Fallback text completion failed: %s", fallback_exc)

            tool_calls: List[Dict[str, Any]] = []
            for entry in collected_calls.values():
                arguments = entry.get("arguments") or ""
                parsed_args = _maybe_json(arguments) if arguments else None
                tool_calls.append(
                    {
                        "id": entry.get("id"),
                        "name": entry.get("name"),
                        "arguments": parsed_args if isinstance(parsed_args, dict) else arguments,
                    }
                )

            return final_text, first_token_latency, tool_calls

        except Exception as e:
            logger.warning("Audio+bimodal stream failed: %s", e)
            return "".join(
                part if isinstance(part, str) else str(part) for part in final_text_parts
            ).strip(), first_token_latency, []

    try:
        available_tools = tool_registry.get_tools_for_category(category) if enable_tools else []
        functions = tool_registry.get_openai_functions() if (enable_tools and available_tools) else None
        tools_schema = _functions_to_tools(functions) if (enable_tools and functions) else None

        base_messages = build_conversation_messages(system, prompt, conversation_turns)
        running_messages = base_messages[:]

        preloaded_tool_results: List[Dict[str, Any]] = []
        if forced_tool_result is not None:
            payload = forced_tool_result.get("result", {}) or {}
            tool_name = forced_tool_result.get("tool_name", "product_knowledge_base_retriever")
            fake_call_id = forced_tool_result.get("id", "prefetch-1")
            call_args: Dict[str, Any] = {}
            if isinstance(payload, dict):
                if "query" in payload:
                    call_args["query"] = payload["query"]
                if "category_hint" in payload:
                    call_args["category_hint"] = payload["category_hint"]
            if not call_args:
                call_args = {"note": "prefetched_context"}

            running_messages.extend(
                [
                    {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": fake_call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps(call_args)},
                        }],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": fake_call_id,
                        "name": tool_name,
                        "content": json.dumps(payload),
                    },
                ]
            )
            preloaded_tool_results.append(
                {
                    "tool_name": tool_name,
                    "result": payload,
                    "success": forced_tool_result.get("success", True),
                    "from_cache": payload.get("from_cache") if isinstance(payload, dict) else None,
                }
            )

        payload_bytes, content_chars = _message_stats(running_messages)

        if openai_client is None:
            # Offline fallback – reuse previous behaviour
            tool_results = preloaded_tool_results[:]
            offline_tool_result = forced_tool_result
            if offline_tool_result is None and enable_tools:
                tool = tool_registry.get_tool("product_knowledge_base_retriever")
                if tool:
                    params: Dict[str, Any] = {"query": prompt}
                    exec_result = tool_executor.execute_tool(tool, params)
                    if isinstance(exec_result, dict) and exec_result.get("success"):
                        payload = exec_result.get("result", {}) or {}
                        tool_results.append({"tool_name": tool.name, "result": payload})

            answer = ""
            if tool_results:
                payload = tool_results[0].get("result", {}) or {}
                recommendations = payload.get("recommendations") if isinstance(payload, dict) else None
                if recommendations:
                    answer = (recommendations[0].get("title") or "").strip()
            if not answer:
                answer = "I'm having trouble fetching products right now."
            if stream_callback:
                stream_callback(answer)
            return answer, tool_results, time.perf_counter() - t0, first_token_latency or 0.0

        # Don't force any specific tool - let LLM decide based on needs
        # Canvas spec is generated separately by canvas_agent for better latency
        tool_choice_param = None

        full_text, ft_latency, streamed_calls = _stream_bimodal_from_audio_model(
            running_messages,
            max_tokens=max_tokens,
            tools=tools_schema,
            tool_choice=tool_choice_param,
        )
        if ft_latency is not None:
            first_token_latency = ft_latency

        tool_results = preloaded_tool_results[:]
        for call in streamed_calls:
            if call.get("name"):
                tool_results.append(
                    {
                        "tool_name": call.get("name"),
                        "arguments": call.get("arguments"),
                        "tool_call_id": call.get("id"),
                    }
                )

        total_elapsed = time.perf_counter() - t0
        logger.info(
            "req_id=%s llm_call stage=audio_stream model=%s enable_tools=%s tool_results=%d first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
            request_id,
            MODEL_AUDIO,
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
