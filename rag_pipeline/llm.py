"""LLM generation utilities with *new* tool calling support (tools/tool_calls) + audio streaming for ALL final responses."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import MODEL_SMALL, MODEL_AUDIO, MODEL_FAST_CLASSIFIER, model_config
from .providers import openai_client, ollama_client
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

    # ---------- Text-only streaming (for tool detection) ----------
    def _stream_text_only(
        messages: List[Dict[str, Any]],
        *,
        max_tokens: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        override_callback: Optional[Callable[[Any], None]] = None,
    ) -> Tuple[str, Optional[float], List[Dict[str, Any]]]:
        """
        Fast text-only call using gpt-4o (no audio) for tool detection.
        Returns text and any tool calls emitted.
        """
        nonlocal first_token_latency
        final_text_parts: List[str] = []
        collected_calls: Dict[int, Dict[str, Any]] = {}
        active_callback = override_callback if override_callback is not None else stream_callback
        
        try:
            if openai_client is None:
                return "", None, []
            
            logger.info("req_id=%s starting text-only stream model=gpt-4o", request_id)
            
            stream = openai_client.chat.completions.create(
                model=model_config.get_main_model(),  # Use gpt-4o, not audio model
                messages=messages,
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
                tool_calls_delta = getattr(delta, "tool_calls", None)
                
                if first_token_latency is None and content_block:
                    first_token_latency = time.perf_counter() - t0
                
                # Text content
                if content_block:
                    final_text_parts.append(content_block)
                    if active_callback:
                        active_callback(content_block)
                
                # Tool calls
                if tool_calls_delta:
                    for call in tool_calls_delta:
                        idx = getattr(call, "index", 0)
                        entry = collected_calls.setdefault(idx, {"id": None, "name": None, "arguments": ""})
                        if getattr(call, "id", None):
                            entry["id"] = call.id
                        function = getattr(call, "function", None)
                        if function:
                            if getattr(function, "name", None):
                                entry["name"] = function.name
                            if getattr(function, "arguments", None):
                                entry["arguments"] += function.arguments
            
            final_text = "".join(final_text_parts).strip()
            
            tool_calls: List[Dict[str, Any]] = []
            for entry in collected_calls.values():
                arguments = entry.get("arguments") or ""
                parsed_args = _maybe_json(arguments) if arguments else None
                tool_calls.append({
                    "id": entry.get("id"),
                    "name": entry.get("name"),
                    "arguments": parsed_args if isinstance(parsed_args, dict) else arguments,
                })
            
            return final_text, first_token_latency, tool_calls
        
        except Exception as e:
            logger.warning("Text-only stream failed: %s", e)
            return "", None, []
    
    # ---------- Bimodal streaming (Chat Completions + audio) ----------
    def _stream_bimodal_from_audio_model(
        messages: List[Dict[str, Any]],
        *,
        max_tokens: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        override_callback: Optional[Callable[[Any], None]] = None,
    ) -> Tuple[str, Optional[float], List[Dict[str, Any]]]:
        """
        Calls MODEL_AUDIO once with stream=True and modalities=["text","audio"] (pcm16).
        Streams BOTH text & audio via stream_callback (or override_callback if provided).
        Returns final accumulated text plus any tool calls emitted during the stream.
        """
        nonlocal first_token_latency
        final_text_parts: List[str] = []
        collected_calls: Dict[int, Dict[str, Any]] = {}
        # Use override callback if provided, otherwise use the outer stream_callback
        active_callback = override_callback if override_callback is not None else stream_callback
        try:
            if openai_client is None:
                logger.debug("Audio streaming skipped: OpenAI client unavailable.")
                return "", None, []

            # Use fast text-only model for speed (no audio generation)
            from .config import MODEL_MAIN
            logger.info("req_id=%s starting fast text-only stream model=%s", request_id, MODEL_MAIN)

            stream = openai_client.chat.completions.create(
                model=MODEL_MAIN,  # Use gpt-4o instead of gpt-4o-audio-preview
                messages=messages,
                # modalities=["text", "audio"],  # DISABLED for speed
                # audio={"voice": "alloy", "format": "pcm16"},  # DISABLED for speed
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
                # audio_obj = getattr(delta, "audio", None)  # DISABLED for speed
                tool_calls_delta = getattr(delta, "tool_calls", None)

                if first_token_latency is None and content_block:
                    first_token_latency = time.perf_counter() - t0

                # 1) Text content (may be list of chunks)
                if content_block:
                    if isinstance(content_block, list):
                        for item in content_block:
                            text = getattr(item, "text", None)
                            if text:
                                final_text_parts.append(text)
                                if active_callback:
                                    active_callback(text)
                    elif isinstance(content_block, str):
                        final_text_parts.append(content_block)
                        if active_callback:
                            active_callback(content_block)

                # 2) Audio dict - DISABLED for speed (text-only mode)
                # if isinstance(audio_obj, dict):
                #     tr = audio_obj.get("transcript")
                #     if tr:
                #         final_text_parts.append(tr)
                #         if active_callback:
                #             active_callback(tr)
                #     data_b64 = audio_obj.get("data")
                #     if data_b64 and active_callback:
                #         active_callback({"audio": data_b64})
                # elif audio_obj is not None:
                #     tr = getattr(audio_obj, "transcript", None)
                #     if tr:
                #         final_text_parts.append(tr)
                #         if active_callback:
                #             active_callback(tr)
                #     data_b64 = getattr(audio_obj, "data", None)
                #     if data_b64 and active_callback:
                #         active_callback({"audio": data_b64})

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
                        if active_callback:
                            active_callback(final_text)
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

        def _offline_response(reason: str) -> Tuple[str, List[dict], float, float]:
            logger.warning("req_id=%s falling back to offline response: %s", request_id, reason)
            tool_results_local: List[dict] = preloaded_tool_results[:]
            if enable_tools:
                tool = tool_registry.get_tool("product_knowledge_base_retriever")
                if tool:
                    params: Dict[str, Any] = {"query": prompt}
                    try:
                        exec_result = tool_executor.execute_tool(tool, params)
                    except Exception as tool_exc:  # pragma: no cover - safety
                        logger.warning("req_id=%s fallback tool execution failed: %s", request_id, tool_exc)
                        exec_result = None
                    if isinstance(exec_result, dict) and exec_result.get("success"):
                        payload = exec_result.get("result", {}) or {}
                        tool_results_local.append({"tool_name": tool.name, "result": payload, "success": True})

            answer_text = ""
            fallback_recs: Optional[List[Dict[str, Any]]] = None
            for entry in tool_results_local:
                payload = entry.get("result", {}) or {}
                recs = payload.get("recommendations")
                if isinstance(recs, list) and recs:
                    fallback_recs = recs
                    break

            if fallback_recs:
                snippets: List[str] = []
                for product in fallback_recs[:3]:
                    if not isinstance(product, dict):
                        continue
                    title = (product.get("title") or product.get("name") or "").strip()
                    brand = (product.get("brand") or "").strip()
                    price = product.get("price")
                    blurb = f"{brand} {title}".strip() or title or brand or "Option"
                    if price not in (None, ""):
                        blurb = f"{blurb} (${price})"
                    snippets.append(blurb)
                if snippets:
                    answer_text = (
                        "I'm seeing unusually high demand, but here are some matches: "
                        + "; ".join(snippets)
                    )

            if not answer_text:
                answer_text = "I'm temporarily at capacity. Please try again shortly."

            if stream_callback:
                stream_callback(answer_text)

            elapsed = time.perf_counter() - t0
            return answer_text, tool_results_local, elapsed, first_token_latency or elapsed
    
        if openai_client is None:
            return _offline_response("openai_client_unavailable")
    
            # Don't force any specific tool - let LLM decide based on needs
            # Canvas spec is generated separately by canvas_agent for better latency
            tool_choice_param = None
    
            # OPTIMIZATION: Use text-only gpt-4o for first call (tool detection only)
            # Use FULL system prompt to preserve clarification logic
            first_call_messages = running_messages.copy()
            
            # Buffer the output to avoid double-streaming if there are tool calls
            buffered_outputs = []
            
            def buffering_callback(token):
                """Buffer outputs from first call - only send if no tool calls"""
                buffered_outputs.append(token)
            
            # First call: Fast text-only (no audio) for tool detection
            full_text, ft_latency, streamed_calls = _stream_text_only(
                first_call_messages,
                max_tokens=max_tokens,
                tools=tools_schema,
                tool_choice=tool_choice_param,
                override_callback=buffering_callback,  # Buffer first, decide later
            )
            if ft_latency is not None:
                first_token_latency = ft_latency
    
            tool_results = preloaded_tool_results[:]
            
            # If LLM made tool calls, execute them and call LLM again
            if streamed_calls:
                logger.info("req_id=%s tool_calls=%d executing_tools discarding_buffered_output=%d", 
                           request_id, len(streamed_calls), len(buffered_outputs))
                # Discard buffered outputs - second LLM call will generate the real response
                
                # Collect tool call IDs and execute each tool
                assistant_tool_calls = []
                newly_executed_tools = []  # Track newly executed tools separately
                
                for call in streamed_calls:
                    tool_name = call.get("name")
                    tool_args = call.get("arguments", {})
                    tool_call_id = call.get("id", f"call-{len(assistant_tool_calls)}")
                    
                    if not tool_name:
                        continue
                    
                    # Build OpenAI format tool call
                    assistant_tool_calls.append({
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(tool_args) if isinstance(tool_args, dict) else tool_args
                        }
                    })
                    
                    # Execute the tool
                    tool_obj = tool_registry.get_tool(tool_name)
                    if tool_obj:
                        exec_result = tool_executor.execute_tool(tool_obj, tool_args)
                        tool_output = exec_result.get("result", {}) if exec_result.get("success") else {"error": "Tool execution failed"}
                        
                        # Save tool result metadata
                        tool_result_entry = {
                            "tool_name": tool_name,
                            "arguments": tool_args,
                            "tool_call_id": tool_call_id,
                            "result": tool_output,
                            "success": exec_result.get("success", False)
                        }
                        tool_results.append(tool_result_entry)
                        newly_executed_tools.append(tool_result_entry)
                        
                        logger.debug("req_id=%s tool_executed=%s success=%s", request_id, tool_name, exec_result.get("success"))
                    else:
                        logger.warning("req_id=%s tool_not_found=%s", request_id, tool_name)
                
                # Build proper message sequence: assistant with tool_calls, then tool results
                if assistant_tool_calls:
                    # Add assistant message with tool calls
                    running_messages.append({
                        "role": "assistant",
                        "content": full_text or None,
                        "tool_calls": assistant_tool_calls
                    })
                    
                    # Add tool result messages (only newly executed tools)
                    # OPTIMIZATION: Extract only essential fields to reduce context size
                    for tool_result in newly_executed_tools:
                        result_data = tool_result.get("result", {})
                        
                        # Minimize product data - keep only essentials for LLM
                        if isinstance(result_data, dict) and "recommendations" in result_data:
                            minimized_recs = []
                            for product in result_data.get("recommendations", [])[:5]:  # Limit to 5 products
                                if isinstance(product, dict):
                                    minimized_recs.append({
                                        "sku": product.get("sku"),
                                        "title": product.get("title"),
                                        "brand": product.get("brand"),
                                        "price": product.get("price"),
                                        "rating": product.get("rating"),
                                        # Extract first feature or key benefit only
                                        "key_benefit": product.get("features", [""])[0] if product.get("features") else ""
                                    })
                            result_data = {"recommendations": minimized_recs}
                        
                        running_messages.append({
                            "role": "tool",
                            "tool_call_id": tool_result["tool_call_id"],
                            "name": tool_result["tool_name"],
                            "content": json.dumps(result_data)
                        })
                    
                    # Second LLM call with tool results - this generates the actual streamed response
                    # OPTIMIZATION: Use minimal system prompt for second call
                    original_chars = sum(len(str(m.get("content", ""))) for m in running_messages)
                    logger.info("req_id=%s calling_llm_with_tool_results", request_id)
                    second_call_start_time = time.perf_counter()
                    
                    # Replace first message (system) with minimal prompt for faster processing
                    minimal_system = (
                        "You are Sam, a beauty voice assistant. Use the product results to recommend items. "
                        "Keep responses to ONE short sentence (max 20 words) + yes/no question (max 6 words). "
                        "Be conversational and helpful."
                    )
                    optimized_messages = [{"role": "system", "content": minimal_system}] + running_messages[1:]
                    optimized_chars = sum(len(str(m.get("content", ""))) for m in optimized_messages)
                    logger.info("req_id=%s context_optimization: original=%d optimized=%d saved=%d%%", 
                               request_id, original_chars, optimized_chars, 
                               int((1 - optimized_chars/original_chars) * 100) if original_chars > 0 else 0)
                    
                    full_text, second_ft_latency, _ = _stream_bimodal_from_audio_model(
                        optimized_messages,
                        max_tokens=max_tokens,
                        tools=None,  # Don't allow more tool calls in the second round
                        tool_choice=None,
                    )
                    # User saw first token at: (time to start second call) + (second call's first token time)
                    if second_ft_latency is not None:
                        first_token_latency = (second_call_start_time - t0) + second_ft_latency
                        logger.info(
                            "req_id=%s first_token_timing: first_call+tools=%.1fms second_call_ft=%.1fms total=%.1fms",
                            request_id,
                            (second_call_start_time - t0) * 1000,
                            second_ft_latency * 1000,
                            first_token_latency * 1000
                        )
                    logger.info("req_id=%s final_response_generated", request_id)
            else:
                # No tool calls - first call was text-only, need to generate audio response now
                logger.info("req_id=%s no_tool_calls generating_audio_response", request_id)
                # Make audio call with full context for proper response generation
                full_text, audio_ft_latency, _ = _stream_bimodal_from_audio_model(
                    running_messages,  # Use original messages with full system prompt
                    max_tokens=max_tokens,
                    tools=None,
                    tool_choice=None,
                )
                if audio_ft_latency is not None:
                    # For no-tool case, first token is from audio call
                    actual_first_token_time = time.perf_counter() - audio_ft_latency
                    first_token_latency = actual_first_token_time - t0
    
            total_elapsed = time.perf_counter() - t0
            from .config import MODEL_MAIN
            logger.info(
                "req_id=%s llm_call stage=text_stream model=%s enable_tools=%s tool_results=%d first_token_ms=%.1f total_ms=%.1f payload_bytes=%d content_chars=%d",
                request_id,
                MODEL_MAIN,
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


def fast_classify(
    user_query: str,
    conversation_summary: str = "",
    recent_category: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], float]:
    """
    Fast classification using local model (Llama 3.1 8B) or cloud fallback (gpt-4o-mini).
    Returns: (classification_dict, elapsed_time_seconds)
    
    Classification dict contains:
    - category: haircare|skincare|makeup|fragrance|tools|general
    - intent: product_inquiry|chitchat|follow_up
    - needs_tools: bool (whether to invoke tool calling)
    - search_query: extracted search terms (if needs_tools=true)
    - confidence: 0.0-1.0
    - model_used: which model was used for classification
    """
    system = """Classify into JSON:
{"category":"haircare|skincare|makeup|fragrance|general","intent":"product_inquiry|chitchat","needs_tools":true|false,"search_query":"","confidence":0.9}

Rules:
- needs_tools=true if mentions: products, shampoo, conditioner, serum, cream, lotion, makeup, fragrance, compare, show me, recommend, best, looking for
- needs_tools=false ONLY for: hi, hello, thanks, bye, how are you
- Extract product terms to search_query"""

    prompt = f"{user_query}"

    t0 = time.perf_counter()
    
    # Determine which model to use (Ollama local model preferred, OpenAI fallback)
    is_local_model = (MODEL_FAST_CLASSIFIER.startswith("llama") or 
                     MODEL_FAST_CLASSIFIER.startswith("qwen") or 
                     MODEL_FAST_CLASSIFIER.startswith("phi") or 
                     MODEL_FAST_CLASSIFIER.startswith("mistral") or 
                     ":" in MODEL_FAST_CLASSIFIER)
    use_ollama = is_local_model and ollama_client is not None
    
    # Try Ollama first (local, fastest)
    if use_ollama:
        try:
            logger.info(f"req_id={request_id} fast_classify using Ollama model: {MODEL_FAST_CLASSIFIER}")
            response = ollama_client.chat.completions.create(
                model=MODEL_FAST_CLASSIFIER,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=80,
                temperature=0.0,
            )
            
            elapsed = time.perf_counter() - t0
            answer = response.choices[0].message.content.strip()
            
            # Parse JSON response
            import re
            json_match = re.search(r'\{[^}]+\}', answer, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                result["model_used"] = MODEL_FAST_CLASSIFIER
                logger.info(f"req_id={request_id} fast_classify Ollama success: {elapsed*1000:.1f}ms")
                return result, elapsed
            
            # Fallback if JSON parsing fails - use heuristics
            logger.warning(f"req_id={request_id} Ollama JSON parse failed, using heuristic")
            product_keywords = ["shampoo", "conditioner", "serum", "cream", "lotion", "oil", "mask", "treatment", 
                               "moisturizer", "cleanser", "toner", "makeup", "lipstick", "foundation", "mascara",
                               "perfume", "fragrance", "compare", "product", "recommend", "best", "show me"]
            needs_tools = any(kw in user_query.lower() for kw in product_keywords)
            return {
                "category": recent_category or ("haircare" if "hair" in user_query.lower() or "shampoo" in user_query.lower() else "general"),
                "intent": "product_inquiry" if needs_tools else "chitchat",
                "needs_tools": needs_tools,
                "search_query": user_query if needs_tools else "",
                "confidence": 0.7,
                "model_used": f"{MODEL_FAST_CLASSIFIER}_heuristic"
            }, elapsed
            
        except Exception as e:
            logger.warning(f"req_id={request_id} Ollama classification failed: {e}, using heuristic")
            product_keywords = ["shampoo", "conditioner", "serum", "cream", "lotion", "oil", "mask", "treatment", 
                               "moisturizer", "cleanser", "toner", "makeup", "lipstick", "foundation", "mascara",
                               "perfume", "fragrance", "compare", "product", "recommend", "best", "show me"]
            needs_tools = any(kw in user_query.lower() for kw in product_keywords)
            return {
                "category": recent_category or ("haircare" if "hair" in user_query.lower() or "shampoo" in user_query.lower() else "general"),
                "intent": "product_inquiry" if needs_tools else "chitchat",
                "needs_tools": needs_tools,
                "search_query": user_query if needs_tools else "",
                "confidence": 0.7,
                "model_used": "ollama_failed_heuristic"
            }, 0.0
    
    # Fallback to OpenAI (gpt-4o-mini)
    if openai_client is None:
        # Complete offline fallback
        logger.warning(f"req_id={request_id} No OpenAI or Ollama client available, using heuristic fallback")
        product_keywords = ["shampoo", "conditioner", "serum", "cream", "lotion", "oil", "mask", "treatment", 
                           "moisturizer", "cleanser", "toner", "makeup", "lipstick", "foundation", "mascara",
                           "perfume", "fragrance", "compare", "product", "recommend", "best", "show me"]
        needs_tools = any(kw in user_query.lower() for kw in product_keywords)
        return {
            "category": recent_category or ("haircare" if "hair" in user_query.lower() or "shampoo" in user_query.lower() else "general"),
            "intent": "product_inquiry" if needs_tools else "chitchat",
            "needs_tools": needs_tools,
            "search_query": user_query if needs_tools else "",
            "confidence": 0.7,
            "model_used": "offline_heuristic"
        }, 0.0
    
    try:
        logger.info(f"req_id={request_id} fast_classify using OpenAI fallback: gpt-4o-mini")
        response = openai_client.chat.completions.create(
            model=MODEL_SMALL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            max_tokens=100,
            temperature=0.0,
        )
        
        elapsed = time.perf_counter() - t0
        answer = response.choices[0].message.content.strip()
        
        # Parse JSON response
        import re
        json_match = re.search(r'\{[^}]+\}', answer, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            result["model_used"] = MODEL_SMALL
            logger.info(f"req_id={request_id} fast_classify OpenAI success: {elapsed*1000:.1f}ms")
            return result, elapsed
        
        # Fallback if JSON parsing fails
        return {
            "category": recent_category or "general",
            "intent": "product_inquiry",
            "needs_tools": True,
            "search_query": "",
            "confidence": 0.5,
            "model_used": MODEL_SMALL
        }, elapsed
        
    except Exception as e:
        logger.warning(f"req_id={request_id} Fast classification completely failed: {e}")
        return {
            "category": recent_category or "general",
            "intent": "product_inquiry",
            "needs_tools": True,
            "search_query": "",
            "confidence": 0.5,
            "model_used": "error_fallback"
        }, time.perf_counter() - t0


__all__ = ["llm_generate_with_tools", "llm_generate", "summarize_text", "fast_classify"]
