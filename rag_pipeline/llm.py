"""LLM generation utilities with tool calling support."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Tuple

from .config import MODEL_SMALL, model_config
from .providers import ollama, openai_client
from .tools import tool_executor, tool_registry


def parse_ollama_tool_calls(response_text: str) -> List[dict]:
    """Parse tool calls from Ollama response text."""
    tool_calls = []
    tool_pattern = r"TOOL_CALL:\s*(\w+)\((.*?)\)"
    matches = re.findall(tool_pattern, response_text, re.DOTALL)

    for match in matches:
        tool_name, params_str = match
        params: Dict[str, Any] = {}
        param_pattern = r'(\w+)=(?:"([^"]+)"|(\w+))'
        param_matches = re.findall(param_pattern, params_str)
        for param_name, quoted_value, bare_value in param_matches:
            params[param_name] = quoted_value or bare_value
        tool_calls.append({"name": tool_name, "parameters": params})

    return tool_calls


def llm_generate_with_tools(
    model: str,
    system: str,
    prompt: str,
    max_tokens: int = 256,
    *,
    is_main_llm: bool = False,
    category: str = "general",
) -> Tuple[str, float, List[dict]]:
    """Generate response with tool calling support."""
    t0 = time.perf_counter()

    if is_main_llm:
        provider = model_config.get_provider()
        actual_model = model_config.get_main_model()
    else:
        provider = "ollama"
        actual_model = model

    tool_results: List[dict] = []

    if provider == "openai" and is_main_llm and openai_client is not None:
        try:
            available_tools = tool_registry.get_tools_for_category(category)
            functions = tool_registry.get_openai_functions() if available_tools else None

            response = openai_client.chat.completions.create(
                model=actual_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.9,
                functions=functions,
                function_call="auto" if functions else None,
            )

            message = response.choices[0].message

            if message.function_call:
                function_name = message.function_call.name
                function_args = json.loads(message.function_call.arguments)

                tool_call_result = tool_executor.execute_tool(
                    tool_registry.get_tool(function_name),
                    function_args,
                )
                tool_results.append(tool_call_result)

                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": None, "function_call": message.function_call},
                    {"role": "function", "name": function_name, "content": json.dumps(tool_call_result)},
                ]

                final_response = openai_client.chat.completions.create(
                    model=actual_model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0.3,
                    top_p=0.9,
                )

                answer = final_response.choices[0].message.content or ""
            else:
                answer = message.content or ""

            elapsed = time.perf_counter() - t0
            return answer, elapsed, tool_results

        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"❌ OpenAI API Error ({actual_model}): {exc}")
            elapsed = time.perf_counter() - t0
            return (
                "I apologize, but I'm having trouble generating a response right now. Please try again.",
                elapsed,
                [],
            )

    try:
        available_tools = tool_registry.get_tools_for_category(category)
        if available_tools and is_main_llm:
            tool_descriptions = []
            for tool in available_tools:
                schema = tool.get_schema()
                func_info = schema["function"]
                tool_descriptions.append(f"- {func_info['name']}: {func_info['description']}")

            enhanced_system = f"""{system}

🔧 IMPORTANT: You have access to these specialized tools for enhanced responses:
{chr(10).join(tool_descriptions)}

⚠️ TOOL USAGE INSTRUCTIONS:
- When users ask about PRICES, INVENTORY, COMPARISONS, or SIZE RECOMMENDATIONS, you MUST use tools
- Format tool calls EXACTLY as: TOOL_CALL: tool_name(param1="value1", param2="value2")
- Use tools for these specific queries:
  * "price", "cost", "how much" → use get_real_time_price
  * "compare", "vs", "versus", "difference" → use compare_products
  * "inventory", "available", "in stock" → use check_inventory
  * "size", "fit", "recommend size" → use get_size_recommendation

EXAMPLES:
User: "What's the price of Nike Pegasus 40?"
You: TOOL_CALL: get_real_time_price(product_name="Nike Pegasus 40")

User: "Compare Nike Pegasus 40 vs Adidas Boston 12"
You: TOOL_CALL: compare_products(product1="Nike Pegasus 40", product2="Adidas Boston 12")

🎯 Always use tools when the query matches these patterns. Then provide a comprehensive answer based on tool results."""
        else:
            enhanced_system = system

        full_prompt = f"<s>[SYSTEM]\n{enhanced_system}\n\n[USER]\n{prompt}\n</s>"
        out = ollama.generate(
            model=actual_model,
            prompt=full_prompt,
            options={
                "num_predict": max_tokens,
                "temperature": 0.3,
                "num_gpu_layers": 9999,
                "num_ctx": 32768,
                "num_batch": 512,
                "num_gpu": -1,
                "use_mmap": True,
                "use_mlock": False,
            },
            keep_alive="30m",
        )

        response_text = out.get("response", "")

        if "TOOL_CALL:" in response_text and is_main_llm:
            tool_calls = parse_ollama_tool_calls(response_text)
            if tool_calls:
                tool_results = tool_executor.execute_multiple_tools(tool_calls, tool_registry)
                tool_results_text = "\n".join(
                    [
                        f"Tool {result['tool_name']}: {json.dumps(result.get('result', result.get('error', 'No result')))}"
                        for result in tool_results
                    ]
                )

                final_prompt = f"""{prompt}

TOOL RESULTS:
{tool_results_text}

Based on the tool results above, provide a comprehensive answer to the user's question."""

                final_full = f"<s>[SYSTEM]\n{system}\n\n[USER]\n{final_prompt}\n</s>"
                final_out = ollama.generate(
                    model=actual_model,
                    prompt=final_full,
                    options={
                        "num_predict": max_tokens,
                        "temperature": 0.3,
                        "num_gpu_layers": 9999,
                        "num_ctx": 32768,
                        "num_batch": 512,
                        "num_gpu": -1,
                        "use_mmap": True,
                        "use_mlock": False,
                    },
                    keep_alive="30m",
                )
                response_text = final_out.get("response", "")

        elapsed = time.perf_counter() - t0
        return response_text, elapsed, tool_results

    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"❌ Ollama API Error ({actual_model}): {exc}")
        elapsed = time.perf_counter() - t0
        return (
            "I apologize, but I'm having trouble generating a response right now. Please try again.",
            elapsed,
            [],
        )


def llm_generate(model: str, system: str, prompt: str, max_tokens: int = 256, *, is_main_llm: bool = False) -> Tuple[str, float]:
    """Backward-compatible generation wrapper."""
    answer, elapsed, _ = llm_generate_with_tools(
        model,
        system,
        prompt,
        max_tokens=max_tokens,
        is_main_llm=is_main_llm,
    )
    return answer, elapsed


def summarize_text(text: str, budget_tokens: int = 120) -> Tuple[str, float]:
    """Generate a compact summary using the small model."""
    system = "You are a concise assistant. Summarize the following conversation into key points. 5 lines max."
    prompt = text[:8000]
    return llm_generate(MODEL_SMALL, system, prompt, max_tokens=budget_tokens)


__all__ = ["parse_ollama_tool_calls", "llm_generate_with_tools", "llm_generate", "summarize_text"]
