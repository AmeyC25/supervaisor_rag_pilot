"""LLM generation utilities with tool calling support."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import MODEL_SMALL, model_config
from .providers import openai_client
from .tools import tool_executor, tool_registry


def build_conversation_messages(
    system: str,
    prompt: str,
    conversation_turns: Optional[List[Any]] = None,
) -> List[Dict[str, str]]:
    """Build OpenAI messages with proper conversation history format."""
    messages = [{"role": "system", "content": system}]
    
    # Add conversation history if provided
    if conversation_turns:
        for turn in conversation_turns[:-1]:  # Exclude the last turn (current query)
            if turn.role in ("user", "assistant"):
                messages.append({"role": turn.role, "content": turn.text})
    
    # Add current prompt
    messages.append({"role": "user", "content": prompt})
    
    return messages


def llm_generate_with_tools(
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 256,
    *,
    is_main_llm: bool = False,
    category: str = "general",
    stream_callback: Optional[Callable[[str], None]] = None,
    forced_tool_result: Optional[dict] = None,
    conversation_turns: Optional[List[Any]] = None,
) -> Tuple[str, List[dict], float]:
    """Generate response with OpenAI tool calling support."""
    t0 = time.perf_counter()
    actual_model = model_config.get_main_model() if is_main_llm else model
    tool_results: List[dict] = []
    e2e_first_token_latency: Optional[float] = None

    try:
        available_tools = tool_registry.get_tools_for_category(category)
        functions = tool_registry.get_openai_functions() if available_tools else None

        # Build conversation messages with history
        base_messages = build_conversation_messages(system, prompt, conversation_turns)

        # If we have a forced tool result, skip the initial call and go straight to streaming
        if forced_tool_result is not None:
            tool_results.append(forced_tool_result)
            
            # Create a fake function call message for context
            fake_function_call = {
                "name": forced_tool_result.get("tool_name", "product_knowledge_base_retriever"),
                "arguments": json.dumps({"query": "cached_context"})
            }
            
            messages = base_messages + [
                {"role": "assistant", "content": None, "function_call": fake_function_call},
                {"role": "function", "name": fake_function_call["name"], "content": json.dumps(forced_tool_result)},
            ]
            
            stream_response = openai_client.chat.completions.create(
                model=actual_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.9,
                stream=True,
            )
            
            answer_parts = []
            for chunk in stream_response:
                if e2e_first_token_latency is None:
                    e2e_first_token_latency = time.perf_counter() - t0
                content = chunk.choices[0].delta.content
                if content:
                    answer_parts.append(content)
                    if stream_callback:
                        stream_callback(content)
            answer = "".join(answer_parts)
            
            return answer, tool_results, e2e_first_token_latency if e2e_first_token_latency is not None else 0.0
        
        # Normal flow: check for tool calls first
        response = openai_client.chat.completions.create(
            model=actual_model,
            messages=base_messages,
            max_tokens=max_tokens,
            temperature=0.3,
            top_p=0.9,
            functions=functions,
            function_call="auto" if functions else None,
            stream=False,  # Initial call is not streamed to check for tool use
        )

        message = response.choices[0].message

        if message.function_call:
            # Tool call detected - execute tool and stream final response
            function_name = message.function_call.name
            function_args = json.loads(message.function_call.arguments)
            tool_call_result = tool_executor.execute_tool(
                tool_registry.get_tool(function_name),
                function_args,
            )
            tool_results.append(tool_call_result)

            messages = base_messages + [
                {"role": "assistant", "content": None, "function_call": message.function_call},
                {"role": "function", "name": function_name, "content": json.dumps(tool_call_result)},
            ]

            final_response_stream = openai_client.chat.completions.create(
                model=actual_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.9,
                stream=True,
            )

            answer_parts = []
            for chunk in final_response_stream:
                if e2e_first_token_latency is None:
                    e2e_first_token_latency = time.perf_counter() - t0
                content = chunk.choices[0].delta.content
                if content:
                    answer_parts.append(content)
                    if stream_callback:
                        stream_callback(content)
            answer = "".join(answer_parts)
        else:
            # No tool call - need to stream the response
            # Re-call with streaming enabled
            stream_response = openai_client.chat.completions.create(
                model=actual_model,
                messages=base_messages,
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.9,
                stream=True,
            )
            
            answer_parts = []
            for chunk in stream_response:
                if e2e_first_token_latency is None:
                    e2e_first_token_latency = time.perf_counter() - t0
                content = chunk.choices[0].delta.content
                if content:
                    answer_parts.append(content)
                    if stream_callback:
                        stream_callback(content)
            answer = "".join(answer_parts)

        return answer, tool_results, e2e_first_token_latency if e2e_first_token_latency is not None else 0.0

    except Exception as exc:
        print(f"❌ OpenAI API Error ({actual_model}): {exc}")
        return (
            "I apologize, but I'm having trouble generating a response right now. Please try again.",
            [],
            e2e_first_token_latency if e2e_first_token_latency is not None else time.perf_counter() - t0,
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
) -> Tuple[str, float, float]:
    """Backward-compatible generation wrapper."""
    answer, _, first_token_latency = llm_generate_with_tools(
        model,
        system,
        prompt,
        max_tokens=max_tokens,
        is_main_llm=is_main_llm,
        stream_callback=stream_callback,
        conversation_turns=conversation_turns,
    )
    return answer, 0.0, first_token_latency


def summarize_text(text: str, budget_tokens: int = 120) -> Tuple[str, float]:
    """Generate a compact summary using the small model."""
    system = "You are a concise assistant. Summarize the following conversation into key points. 5 lines max."
    prompt = text[:8000]
    summary, elapsed, _ = llm_generate(MODEL_SMALL, system, prompt, max_tokens=budget_tokens)
    return summary, elapsed


__all__ = ["llm_generate_with_tools", "llm_generate", "summarize_text"]
