"""LLM generation utilities with *new* tool calling support (tools/tool_calls)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import MODEL_SMALL, model_config
from .providers import openai_client
from .tools import tool_executor, tool_registry


logger = logging.getLogger(__name__)


def build_conversation_messages(
    system: str,
    prompt: str,
    conversation_turns: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """Build OpenAI messages with proper conversation history format."""
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]

    # Add conversation history if provided
    if conversation_turns:
        for turn in conversation_turns[:-1]:  # Exclude the last turn (current query)
            if turn.role in ("user", "assistant"):
                messages.append({"role": turn.role, "content": turn.text})

    # Current user turn
    messages.append({"role": "user", "content": prompt})
    return messages

def _functions_to_tools(functions):
    if not functions:
        return None
    # functions is a list of {"name","description","parameters"} from your registry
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
    is_main_llm: bool = False,
    category: str = "general",
    stream_callback: Optional[Callable[[str], None]] = None,
    enable_tools: bool = True,
    forced_tool_result: Optional[dict] = None,
    conversation_turns: Optional[List[Any]] = None,
    request_id: Optional[str] = None,
) -> Tuple[str, List[dict], float, float]:

    t0 = time.perf_counter()
    actual_model = model_config.get_main_model() if is_main_llm else model
    tool_results: List[dict] = []
    first_token_latency: Optional[float] = None

    def _stream_response(messages: List[Dict[str, Any]]) -> str:
        nonlocal first_token_latency
        parts: List[str] = []
        stream = openai_client.chat.completions.create(
            model=actual_model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.3,
            top_p=0.9,
            stream=True,
        )
        for chunk in stream:
            if first_token_latency is None:
                first_token_latency = time.perf_counter() - t0
            delta = chunk.choices[0].delta
            if delta and delta.content:
                parts.append(delta.content)
                if stream_callback:
                    stream_callback(delta.content)
        return "".join(parts)

    try:
        available_tools = tool_registry.get_tools_for_category(category) if enable_tools else []
        functions = tool_registry.get_openai_functions() if enable_tools and available_tools else None
        tools_schema = _functions_to_tools(functions) if enable_tools and functions else None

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
            full_text = _stream_response(running)
            total_elapsed = time.perf_counter() - t0
            logger.info(
                "req_id=%s llm_call stage=forced model=%s enable_tools=%s tool_results=%d first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
                request_id,
                actual_model,
                enable_tools,
                len(tool_results),
                (first_token_latency or 0.0) * 1000,
                total_elapsed * 1000,
                payload_bytes,
                content_chars,
            )
            return full_text, tool_results, total_elapsed, first_token_latency or total_elapsed

        executed: List[dict] = []
        msg: Optional[Dict[str, Any]] = None

        if tools_schema:
            payload_bytes, content_chars = _message_stats(base_messages)
            probe_start = time.perf_counter()
            resp = openai_client.chat.completions.create(
                model=actual_model,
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

        if not executed:
            payload_bytes, content_chars = _message_stats(base_messages)
            full_text = _stream_response(base_messages)
            total_elapsed = time.perf_counter() - t0
            logger.info(
                "req_id=%s llm_call stage=direct model=%s enable_tools=%s tool_results=0 first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
                request_id,
                actual_model,
                enable_tools,
                (first_token_latency or 0.0) * 1000,
                total_elapsed * 1000,
                payload_bytes,
                content_chars,
            )
            return full_text, [], total_elapsed, first_token_latency or total_elapsed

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
        full_text = _stream_response(running)
        tool_results = [{"tool_name": x["name"], "result": x["result"]} for x in executed]
        total_elapsed = time.perf_counter() - t0
        logger.info(
            "req_id=%s llm_call stage=tool_response model=%s enable_tools=%s tool_results=%d first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
            request_id,
            actual_model,
            enable_tools,
            len(tool_results),
            (first_token_latency or 0.0) * 1000,
            total_elapsed * 1000,
            payload_bytes,
            content_chars,
        )
        return full_text, tool_results, total_elapsed, first_token_latency or total_elapsed

    except Exception as exc:
        print(f"❌ OpenAI API Error ({actual_model}): {exc}")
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
    is_main_llm: bool = False,
    stream_callback: Optional[Callable[[str], None]] = None,
    conversation_turns: Optional[List[Any]] = None,
    request_id: Optional[str] = None,
) -> Tuple[str, float, float]:
    """Backward-compatible generation wrapper."""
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
    """Generate a compact summary using the small model."""
    system = "You are a concise assistant. Summarize the following conversation into key points. 5 lines max."
    prompt = text[:8000]
    summary, elapsed, _ = llm_generate(
        MODEL_SMALL,
        system,
        prompt,
        max_tokens=budget_tokens,
        request_id=request_id,
    )
    return summary, elapsed


__all__ = ["llm_generate_with_tools", "llm_generate", "summarize_text"]


############################LEGACY FUNCTION CALLING CODE, OLDER MODEL MAY ONLY WORK WITH THIS CODE############
# """LLM generation utilities with tool calling support."""

# from __future__ import annotations

# import json
# import re
# import time
# from typing import Any, Callable, Dict, List, Optional, Tuple

# from .config import MODEL_SMALL, model_config
# from .providers import openai_client
# from .tools import tool_executor, tool_registry


# def build_conversation_messages(
#     system: str,
#     prompt: str,
#     conversation_turns: Optional[List[Any]] = None,
# ) -> List[Dict[str, str]]:
#     """Build OpenAI messages with proper conversation history format."""
#     messages = [{"role": "system", "content": system}]
    
#     # Add conversation history if provided
#     if conversation_turns:
#         for turn in conversation_turns[:-1]:  # Exclude the last turn (current query)
#             if turn.role in ("user", "assistant"):
#                 messages.append({"role": turn.role, "content": turn.text})
    
#     # Add current prompt
#     messages.append({"role": "user", "content": prompt})
    
#     return messages


# def llm_generate_with_tools(
#     model: str,
#     system: str,
#     prompt: str,
#     max_tokens: int = 256,
#     *,
#     is_main_llm: bool = False,
#     category: str = "general",
#     stream_callback: Optional[Callable[[str], None]] = None,
#     forced_tool_result: Optional[dict] = None,
#     conversation_turns: Optional[List[Any]] = None,
# ) -> Tuple[str, List[dict], float]:
#     """Generate response with OpenAI tool calling support."""
#     t0 = time.perf_counter()
#     actual_model = model_config.get_main_model() if is_main_llm else model
#     tool_results: List[dict] = []
#     e2e_first_token_latency: Optional[float] = None

#     try:
#         available_tools = tool_registry.get_tools_for_category(category)
#         functions = tool_registry.get_openai_functions() if available_tools else None

#         # Build conversation messages with history
#         base_messages = build_conversation_messages(system, prompt, conversation_turns)

#         # If we have a forced tool result, skip the initial call and go straight to streaming
#         if forced_tool_result is not None:
#             tool_results.append(forced_tool_result)
            
#             # Create a fake function call message for context
#             fake_function_call = {
#                 "name": forced_tool_result.get("tool_name", "product_knowledge_base_retriever"),
#                 "arguments": json.dumps({"query": "cached_context"})
#             }
            
#             messages = base_messages + [
#                 {"role": "assistant", "content": None, "function_call": fake_function_call},
#                 {"role": "function", "name": fake_function_call["name"], "content": json.dumps(forced_tool_result)},
#             ]
            
#             stream_response = openai_client.chat.completions.create(
#                 model=actual_model,
#                 messages=messages,
#                 max_tokens=max_tokens,
#                 temperature=0.3,
#                 top_p=0.9,
#                 stream=True,
#             )
            
#             answer_parts = []
#             for chunk in stream_response:
#                 if e2e_first_token_latency is None:
#                     e2e_first_token_latency = time.perf_counter() - t0
#                 content = chunk.choices[0].delta.content
#                 if content:
#                     answer_parts.append(content)
#                     if stream_callback:
#                         stream_callback(content)
#             answer = "".join(answer_parts)
            
#             return answer, tool_results, e2e_first_token_latency if e2e_first_token_latency is not None else 0.0
        
#         # Normal flow: check for tool calls first
#         response = openai_client.chat.completions.create(
#             model=actual_model,
#             messages=base_messages,
#             max_tokens=max_tokens,
#             temperature=0.3,
#             top_p=0.9,
#             functions=functions,
#             function_call="auto" if functions else None,
#             stream=False,  # Initial call is not streamed to check for tool use
#         )

#         message = response.choices[0].message

#         if message.function_call:
#             # Tool call detected - execute tool and stream final response
#             function_name = message.function_call.name
#             function_args = json.loads(message.function_call.arguments)
#             tool_call_result = tool_executor.execute_tool(
#                 tool_registry.get_tool(function_name),
#                 function_args,
#             )
#             tool_results.append(tool_call_result)

#             messages = base_messages + [
#                 {"role": "assistant", "content": None, "function_call": message.function_call},
#                 {"role": "function", "name": function_name, "content": json.dumps(tool_call_result)},
#             ]

#             final_response_stream = openai_client.chat.completions.create(
#                 model=actual_model,
#                 messages=messages,
#                 max_tokens=max_tokens,
#                 temperature=0.3,
#                 top_p=0.9,
#                 stream=True,
#             )

#             answer_parts = []
#             for chunk in final_response_stream:
#                 if e2e_first_token_latency is None:
#                     e2e_first_token_latency = time.perf_counter() - t0
#                 content = chunk.choices[0].delta.content
#                 if content:
#                     answer_parts.append(content)
#                     if stream_callback:
#                         stream_callback(content)
#             answer = "".join(answer_parts)
#         else:
#             # No tool call - need to stream the response
#             # Re-call with streaming enabled
#             stream_response = openai_client.chat.completions.create(
#                 model=actual_model,
#                 messages=base_messages,
#                 max_tokens=max_tokens,
#                 temperature=0.3,
#                 top_p=0.9,
#                 stream=True,
#             )
            
#             answer_parts = []
#             for chunk in stream_response:
#                 if e2e_first_token_latency is None:
#                     e2e_first_token_latency = time.perf_counter() - t0
#                 content = chunk.choices[0].delta.content
#                 if content:
#                     answer_parts.append(content)
#                     if stream_callback:
#                         stream_callback(content)
#             answer = "".join(answer_parts)

#         return answer, tool_results, e2e_first_token_latency if e2e_first_token_latency is not None else 0.0

#     except Exception as exc:
#         print(f"❌ OpenAI API Error ({actual_model}): {exc}")
#         return (
#             "I apologize, but I'm having trouble generating a response right now. Please try again.",
#             [],
#             e2e_first_token_latency if e2e_first_token_latency is not None else time.perf_counter() - t0,
#         )


# def llm_generate(
#     model: str,
#     system: str,
#     prompt: str,
#     max_tokens: int = 256,
#     *,
#     is_main_llm: bool = False,
#     stream_callback: Optional[Callable[[str], None]] = None,
#     conversation_turns: Optional[List[Any]] = None,
# ) -> Tuple[str, float, float]:
#     """Backward-compatible generation wrapper."""
#     answer, _, first_token_latency = llm_generate_with_tools(
#         model,
#         system,
#         prompt,
#         max_tokens=max_tokens,
#         is_main_llm=is_main_llm,
#         stream_callback=stream_callback,
#         conversation_turns=conversation_turns,
#     )
#     return answer, 0.0, first_token_latency


# def summarize_text(text: str, budget_tokens: int = 120) -> Tuple[str, float]:
#     """Generate a compact summary using the small model."""
#     system = "You are a concise assistant. Summarize the following conversation into key points. 5 lines max."
#     prompt = text[:8000]
#     summary, elapsed, _ = llm_generate(MODEL_SMALL, system, prompt, max_tokens=budget_tokens)
#     return summary, elapsed


# __all__ = ["llm_generate_with_tools", "llm_generate", "summarize_text"]
