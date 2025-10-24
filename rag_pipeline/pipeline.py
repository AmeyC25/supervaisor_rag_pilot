"""High-level pipeline orchestration and CLI demo."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from enhanced_knowledge_base import ProductDoc, create_comprehensive_knowledge_base

from .cache import SemanticCache
from .config import (
    MODEL_EMBED,
    MODEL_MAIN,
    MODEL_SMALL,
    RAW_TURNS_KEPT,
    SUMMARIZE_THRESHOLD_TOKENS,
    TOPK_PASSAGES,
    TOPK_RETRIEVE,
    model_config,
)
from .index import Doc, EnhancedVectorIndex
from .knowledge import load_product_docs_from_json
from .llm import llm_generate, llm_generate_with_tools, summarize_text
from .memory import Memory
from .performance import performance_profiler
from .prompts import build_professional_answer_prompt, get_professional_system_prompt
from .providers import openai_client
from .semantic import classify_category_nlp, classify_intent
from .tools import tool_registry
from .utils import token_count
from .recommendation_system import ProductRecommendationSystem


CONTEXT_REUSE_SIM_THRESHOLD = 0.78
CONTEXT_REUSE_RECENCY_SECONDS = 15 * 60

NO_KB_ANSWER = (
    "I checked our product knowledge base but couldn’t find anything on that yet. "
    "Feel free to ask about another item or provide more details."
)
PRODUCTS_FILE = "product.json"
rec_system = ProductRecommendationSystem(
    "not-set",  # Won't error if not set
    PRODUCTS_FILE
)
tool_registry.add_tool_dependencies({"rec_system": rec_system, "TOPK_RETRIEVE": TOPK_RETRIEVE})


class EnhancedPipeline:
    """End-to-end retrieval augmented generation pipeline."""

    def __init__(self, index: EnhancedVectorIndex, cache: SemanticCache, memory: Memory):
        self.index = index
        self.cache = cache
        self.memory = memory

    def _select_reusable_context(
        self, query_emb: np.ndarray, query_text: str, recent_category: Optional[str] = None, 
        continuation_score: float = 0.0, classified_category: Optional[str] = None
    ) -> Optional[Tuple[str, Any, float, float]]:
        """
        Check if any cached tool context is reusable based on similarity.
        Uses adaptive threshold based on query length and continuation signals.
        Returns: (category, cached_context, similarity, age_seconds) or None
        """
        from .utils import cosine
        
        all_contexts = self.memory.get_all_recent_tool_contexts()
        if not all_contexts:
            print("DEBUG: No cached contexts found for reuse")
            return None

        print(f"DEBUG: Checking {len(all_contexts)} cached contexts for reuse")
        current_time = time.time()
        best_match = None
        best_similarity = 0.0
        
        # Adaptive threshold based on query characteristics
        query_words = query_text.lower().split()
        query_lower = query_text.lower()
        is_short_query = len(query_words) <= 8  # Increased from 5 to 8
        
        # Check if this is a NEW product request (strong signal words)
        new_product_signals = ['looking for', 'want', 'need', 'suggest', 'recommend', 
                               'show me', 'find', 'get me', 'give me', 'i am looking']
        is_new_request = any(signal in query_lower for signal in new_product_signals)
        
        # Lower threshold for short queries that are likely follow-ups
        # BUT NOT if it's a clear new product request
        adaptive_threshold = CONTEXT_REUSE_SIM_THRESHOLD
        if is_new_request:
            # For new product requests, use high threshold to avoid reusing old context
            adaptive_threshold = CONTEXT_REUSE_SIM_THRESHOLD
            print(f"DEBUG: New product request detected, using standard threshold: {adaptive_threshold}")
        elif is_short_query and continuation_score > 0.10:  # Lowered from 0.15 to 0.10
            adaptive_threshold = 0.10  # Even lower for obvious follow-ups
            print(f"DEBUG: Short follow-up detected, using lower threshold: {adaptive_threshold}")
        elif continuation_score > 0.25:  # Lowered from 0.3 to 0.25
            adaptive_threshold = 0.40  # Medium threshold for continuations
            print(f"DEBUG: Continuation detected, using medium threshold: {adaptive_threshold}")

        for ctx in all_contexts:
            age = current_time - ctx.timestamp
            if age > CONTEXT_REUSE_RECENCY_SECONDS:
                print(f"DEBUG: Context from category={ctx.category} too old ({age:.1f}s)")
                continue

            # Boost similarity if category matches recent category
            cached_query_emb = np.array(ctx.query_embedding, dtype=np.float32)
            similarity = cosine(query_emb, cached_query_emb)
            
            # Keyword boost: if query mentions category/product type, boost that context significantly
            query_lower = query_text.lower()
            ctx_category_lower = ctx.category.lower()
            ctx_query_lower = ctx.query.lower()
            
            # Extract key product terms from both queries
            product_keywords = ['shampoo', 'serum', 'fragrance', 'perfume', 'lipstick', 'blush', 
                              'cream', 'lotion', 'oil', 'shoe', 'mascara', 'foundation']
            
            # Check if query mentions specific product type from cached context
            keyword_matched = False
            for keyword in product_keywords:
                if keyword in query_lower and keyword in ctx_query_lower:
                    keyword_boost = 0.30
                    original_sim = similarity
                    similarity = min(1.0, similarity + keyword_boost)
                    print(f"DEBUG: Keyword '{keyword}' match boost: {original_sim:.3f} -> {similarity:.3f}")
                    keyword_matched = True
                    break
            
            # IMPORTANT: Penalize if cached category doesn't match the classified category
            # This prevents reusing skincare context when asking for fragrance
            if classified_category and ctx.category != classified_category and not keyword_matched:
                # Penalize cross-category matches heavily
                similarity *= 0.3
                print(f"DEBUG: Cross-category penalty: cached={ctx.category} vs classified={classified_category}, similarity reduced to {similarity:.3f}")
            
            # If recent category matches and it's a short query, give a boost
            if recent_category and ctx.category == recent_category and is_short_query:
                similarity_boost = 0.15
                original_sim = similarity
                similarity = min(1.0, similarity + similarity_boost)
                print(f"DEBUG: Category match boost: {original_sim:.3f} -> {similarity:.3f}")
            
            print(f"DEBUG: Similarity with cached query '{ctx.query[:50]}...' = {similarity:.3f} (threshold: {adaptive_threshold:.3f})")

            if similarity > best_similarity and similarity >= adaptive_threshold:
                best_similarity = similarity
                best_match = (ctx.category, ctx, similarity, age)

        if best_match:
            print(f"DEBUG: Best match found with similarity={best_similarity:.3f}")
        else:
            print(f"DEBUG: No match above threshold {adaptive_threshold:.3f}")

        return best_match

    def _build_forced_tool_result(
        self, cached_context: Any, similarity: float
    ) -> Dict[str, Any]:
        """Build a forced tool result from cached context."""
        return {
            "tool_name": "product_knowledge_base_retriever",
            "result": {
                "success": True,
                "recommendations": cached_context.recommendations,
                "from_cache": True,
                "cache_similarity": similarity,
            },
            "success": True,
        }

    def handle(self, user_q: str, stream_callback: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()
        answer_tokens: List[str] = []

        def emit(token: str) -> None:
            if not token:
                return
            answer_tokens.append(token)
            if stream_callback:
                stream_callback(token)

        t0 = time.perf_counter()
        true_recent_category = self.memory.get_last_user_category()
        cat, confidence, metrics = classify_category_nlp(user_q, self.memory, true_recent_category)

        intent = classify_intent(user_q)
        timings["classification_ms"] = (time.perf_counter() - t0) * 1000
        print(
            "Step classification: user_q=%r recent_category=%s predicted_category=%s confidence=%.3f intent=%s metrics=%s timing_ms=%.2f \n\n"
            % (
                user_q,
                true_recent_category,
                cat,
                confidence,
                intent,
                metrics,
                timings["classification_ms"],
            )
        )

        context_inherited = metrics.get("context_inherited", False)
        recent_category = metrics.get("recent_category")

        t0 = time.perf_counter()
        res = openai_client.embeddings.create(input=[user_q], model=MODEL_EMBED)
        q_emb = np.array(res.data[0].embedding, dtype=np.float32)
        timings["embed_ms"] = (time.perf_counter() - t0) * 1000
        print(
            "Step embedding: category=%s intent=%s vector_shape=%s timing_ms=%.2f \n\n"
            % (cat, intent, q_emb.shape, timings["embed_ms"])
        )

        # Check for reusable context based on similarity
        continuation_score = metrics.get("continuation_score", 0.0)
        reuse_decision = self._select_reusable_context(
            q_emb, user_q, true_recent_category, continuation_score, cat
        )
        if reuse_decision:
            reuse_category, reuse_context, reuse_similarity, reuse_age = reuse_decision
            print(
                "Step context_reuse_decision: reusing cached context from category=%s similarity=%.3f age_s=%.1f"
                % (reuse_category, reuse_similarity, reuse_age)
            )
            cat = reuse_category
            metrics["context_inherited"] = True
            metrics["recent_category"] = reuse_category
            metrics["reuse_similarity"] = reuse_similarity
        else:
            metrics["reuse_similarity"] = 0.0

        t0 = time.perf_counter()
        cached = self.cache.lookup(cat, q_emb)
        timings["cache_lookup_ms"] = (time.perf_counter() - t0) * 1000
        print(
            "Step cache_lookup: category=%s cache_hit=%s timing_ms=%.2f"
            % (cat, bool(cached), timings["cache_lookup_ms"])
        )
        if cached:
            t_end = time.perf_counter()
            e2e_ms = (t_end - t_start) * 1000
            print(
                "Step cache_return: category=%s intent=%s answer_preview=%r timing_ms=%.2f total_ms=%.2f"
                % (cat, intent, str(cached)[:120], timings["cache_lookup_ms"], e2e_ms)
            )
            return {
                "category": cat,
                "intent": intent,
                "cached": True,
                "answer": cached,
                "timings_ms": {**timings, "e2e_ms": e2e_ms},
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
                "answer_stream": [cached],
            }

        st = self.memory.get(cat)
        self.memory.append_user(cat, user_q, None)

        t0 = time.perf_counter()
        last_k = self.memory.last_k_text(cat, RAW_TURNS_KEPT)
        full = self.memory.full_text(cat)
        full_tokens = token_count(full)
        turn_count = min(len(st.turns), RAW_TURNS_KEPT)
        use_summary = full_tokens >= SUMMARIZE_THRESHOLD_TOKENS or (st.rolling_summary is not None)

        summary_time_ms = 0.0
        if use_summary and not st.rolling_summary:
            st.rolling_summary, dt = summarize_text(full, budget_tokens=120)
            summary_time_ms = dt * 1000
            print(
                "Step rolling_summary_build: category=%s summary_len=%d timing_ms=%.2f"
                % (cat, len(st.rolling_summary), summary_time_ms)
            )
        timings["summarizer_ms"] = summary_time_ms
        timings["context_build_ms"] = (time.perf_counter() - t0) * 1000
        print(
            "Step context_build: category=%s use_summary=%s summary_present=%s summary_time_ms=%.2f context_time_ms=%.2f last_k_turns=%d full_tokens=%d"
            % (
                cat,
                use_summary,
                st.rolling_summary is not None,
                timings["summarizer_ms"],
                timings["context_build_ms"],
                turn_count,
                full_tokens,
            )
        )
        allow_direct_answer = True

        if intent == "chitchat":
            system = get_professional_system_prompt(cat, allow_direct_answer=allow_direct_answer)
            prompt = build_professional_answer_prompt(st.rolling_summary, last_k, user_q)
            answer, gen_dt, first_latency = llm_generate(
                MODEL_SMALL,
                system,
                prompt,
                max_tokens=80,
                is_main_llm=False,
                stream_callback=emit,
                conversation_turns=st.turns,
            )
            self.memory.append_assistant(cat, answer)
            self.cache.write(cat, q_emb, user_q, answer)
            
            first_latency = first_latency if first_latency is not None else 0.0
            timings["chitchat_first_token_ms"] = first_latency * 1000
            timings["chitchat_ms"] = max(gen_dt - first_latency, 0.0) * 1000
            timings["e2e_ms"] = first_latency * 1000
            print(
                "Step chitchat_generation: category=%s answer_preview=%r timing_ms=%.2f total_ms=%.2f"
                % (cat, str(answer)[:120], timings["chitchat_ms"], timings["e2e_ms"])
            )
            return {
                "category": cat,
                "intent": intent,
                "cached": False,
                "answer": answer,
                "timings_ms": timings,
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
                "answer_stream": answer_tokens or [answer],
            }

        # Prepare context reuse based on similarity decision
        top_recommendations: List[Dict[str, Any]] = []
        forced_tool_result: Optional[Dict[str, Any]] = None

        if reuse_decision:
            reuse_category, reuse_context, reuse_similarity, reuse_age = reuse_decision
            allow_direct_answer = True
            top_recommendations = reuse_context.recommendations
            forced_tool_result = self._build_forced_tool_result(reuse_context, reuse_similarity)
            print(
                "Step reuse_cached_context: category=%s cached_products=%d similarity=%.3f"
                % (cat, len(top_recommendations), reuse_similarity)
            )

        system = get_professional_system_prompt(cat, allow_direct_answer=allow_direct_answer)

        prompt = build_professional_answer_prompt(
            st.rolling_summary,
            last_k,
            user_q,
            product_contexts=top_recommendations if top_recommendations else None,
        )
        print(
            "Step prompt_build: category=%s prompt_length=%d system_length=%d"
            % (cat, len(prompt), len(system))
        )

        max_tokens = 1024

        if forced_tool_result is None:
            answer, tool_results, first_latency = llm_generate_with_tools(
                MODEL_MAIN,
                system,
                prompt,
                max_tokens=max_tokens,
                is_main_llm=True,
                category=cat,
                stream_callback=emit,
                conversation_turns=st.turns,
            )
        else:
            answer, tool_results, first_latency = llm_generate_with_tools(
                MODEL_MAIN,
                system,
                prompt,
                max_tokens=max_tokens,
                is_main_llm=True,
                category=cat,
                stream_callback=emit,
                forced_tool_result=forced_tool_result,
                conversation_turns=st.turns,
            )

        print(
            "Step main_llm_call: category=%s answer_preview=%r max_tokens=%d tools_invoked=%d"
            % (cat, str(answer)[:120], max_tokens, len(tool_results))
        )

        if forced_tool_result is None and tool_results:
            tool_output = tool_results[0].get("result", {})
            recommendations = tool_output.get("recommendations")
            if tool_output.get("success") and recommendations:
                self.memory.store_tool_context(
                    cat,
                    user_q,
                    q_emb.tolist(),
                    recommendations,
                    max_entries=3,
                )
                print(
                    "Step store_tool_context: category=%s stored=%d_products"
                    % (cat, len(recommendations))
                )

        self.memory.append_assistant(cat, answer)
        self.cache.write(cat, q_emb, user_q, answer)

        first_latency = first_latency if first_latency is not None else 0.0
        timings["main_llm_first_token_ms"] = first_latency * 1000
        timings["main_llm_ms"] = 0.0
        timings["e2e_ms"] = first_latency * 1000
        print(
            "Step final_response: category=%s intent=%s tools_used=%s total_ms=%.2f"
            % (
                cat,
                intent,
                [result.get("tool_name") for result in tool_results if result.get("success")],
                timings["e2e_ms"],
            )
        )

        return {
            "category": cat,
            "intent": intent,
            "cached": False,
            "answer": answer,
            "timings_ms": timings,
            "context_inherited": context_inherited,
            "recent_category": recent_category,
            "nlp_metrics": metrics,
            "tools_used": [result["tool_name"] for result in tool_results if result.get("success")],
            "tool_results": tool_results,
            "answer_stream": answer_tokens or [answer],
        }


def _load_knowledge_base() -> tuple[List[ProductDoc], str]:
    product_json_path = os.path.join(os.path.dirname(__file__), "..", "product.json")
    product_json_path = os.path.abspath(product_json_path)
    product_docs = load_product_docs_from_json(product_json_path)
    kb_source = os.path.basename(product_json_path)
    if not product_docs:
        product_docs = create_comprehensive_knowledge_base()
        kb_source = "built-in demo dataset"
    return product_docs, kb_source


def demo():
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OpenAI API key not found!")
        print("   System will run with Ollama only (local processing)")
        print("   To enable OpenAI features: export OPENAI_API_KEY='your-api-key-here'")
        print("   Continuing with Ollama-powered operation...\n")

    index = EnhancedVectorIndex(MODEL_EMBED)
    product_docs, kb_source = _load_knowledge_base()
    index.add_product_docs(product_docs)
    index.build()

    cache = SemanticCache()
    memory = Memory()
    pipeline = EnhancedPipeline(index, cache, memory)

    print("\n" + "=" * 80)
    print("🚀 Enhanced RAG Chat - AI Sales Assistant")
    print("=" * 80)
    config_info = model_config.get_info()
    print(f"🤖 Main LLM: {config_info['current_model']} ({config_info['provider'].upper()})")
    print(f"🔍 Embeddings: {MODEL_EMBED} (OpenAI)")
    print(f"⚡ Small Tasks: {MODEL_SMALL} (OpenAI)")
    print(f"📚 Knowledge Base: {len(product_docs)} documents from {kb_source}")
    sample_titles = ", ".join(doc.title for doc in product_docs[:3])
    if sample_titles:
        print(f"🛍️ Sample products: {sample_titles}")
    print("\nCommands:")
    print("  'quit' - exit")
    print("  'help' - show examples")
    print("  'stats' - system info")
    print("  'model info' - show current model configuration")
    print("  'tools' - show available tools")
    print("  'report' - generate performance report")
    print("  'export json' - export detailed data as JSON")
    print("  'export csv' - export detailed data as CSV")
    print("  'export html' - generate HTML report file")
    print("=" * 80 + "\n")

    total_queries = 0
    total_time = 0.0
    # scenarios = [
    #     "switch openai gpt-4o-mini",
    #     "What's the current price of Nike Pegasus 40?",
    #     "Compare Nike Pegasus 40 with Adidas Boston 12 features",
    #     "Check inventory for Nike Pegasus 40 in size 10",
    #     "Get size recommendation for Nike Pegasus 40 for a runner with 26cm feet",
    #     "hey",
    #     "you there?",
    #     "ok listen carefully...",
    #     "What’s the heel-to-toe drop for Nike Pegasus 40?",
    #     "remind me again the drop on pegasus 40?",
    #     "sorry i forgot, drop for pegasus 40 in mm please",
    #     "pegusas 40 *typo*… the ‘dropp’ is same as v39 right?",
    #     "actually ignore that. is the outsole good on wet roads?",
    #     "hmm your answer sounds generic. cite the source doc id.",
    #     "ok but if i run 5k every day, will it last 6 months? give a short estimate",
    #     "explain like i’m 5 in 2 bullets",
    #     "now explain like a shoe engineer, keep it short",
    #     "tell me more about the Pegasus 40 upper #1",
    #     "tell me more about the Pegasus 40 upper #2",
    #     "tell me more about the Pegasus 40 upper #3",
    #     "tell me more about the Pegasus 40 midsole #1",
    #     "tell me more about the Pegasus 40 midsole #2",
    #     "tell me more about the Pegasus 40 midsole #3",
    #     "tell me more about the Pegasus 40 outsole #1",
    #     "tell me more about the Pegasus 40 outsole #2",
    #     "tell me more about the Pegasus 40 outsole #3",
    #     "list 5 pros and 5 cons of Pegasus 40 for daily training",
    #     "summarize everything we discussed on pegasus so far in 5 lines",
    #     "fine. switch topic—Compare Adidas Boston 12 with Nike Pegasus 40 cushioning.",
    #     "wait, only Boston 12 midsole vs Pegasus 40 midsole; 3 bullets",
    #     "actually… which one rides firmer? one-word answer only",
    #     "now give me details again with citations",
    #     "i changed my mind, forget all that. what’s the drop for pegasus 40?",
    #     "ok last time: DROP for Pegasus 40???",
    #     "i said ignore previous, but also remember it… does that make sense?",
    #     "btw who is the president of india today?",
    #     "sorry sorry back to shoes.",
    #     "Is Head & Shoulders Supreme safe for color-treated hair?",
    #     "give me only a yes/no first",
    #     "now explain why in one sentence",
    #     "give 2 caveats I should know",
    #     "cool.",
    # ]
    scenarios= []


    while True:
        try:
            if scenarios:
                user_input = scenarios.pop(0)
                print(f"💬 You: {user_input}")
            else:
                user_input = input("💬 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"quit", "exit"}:
            print("👋 Goodbye!")
            break
        if cmd == "help":
            print("Examples:\n - Recommend a running shoe for daily training\n - Compare Nike Pegasus 40 vs Adidas Boston 12\n - Do you have a serum for oily skin?\n - Check inventory for size 10")
            continue
        if cmd == "stats":
            info = model_config.get_info()
            print(f"🤖 Main LLM: {info['current_model']} ({info['provider']})")
            print(f"🔍 KB documents: {len(product_docs)}")
            continue
        if cmd.startswith("switch openai"):
            print("Model switching is disabled in this version.")
            continue
        if cmd.startswith("switch ollama"):
            print("Model switching is disabled in this version.")
            continue
        if cmd == "model info":
            print(model_config.get_info())
            continue
        if cmd == "tools":
            available = tool_registry.get_all_tools()
            print("🔧 Available tools:")
            for tool in available:
                schema = tool.get_schema()["function"]
                print(f" - {schema['name']}: {schema['description']}")
            continue
        if cmd.startswith("export "):
            export_format = cmd.split(maxsplit=1)[1]
            data = performance_profiler.export_detailed_data(export_format)
            filename = f"pipeline_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{export_format}"
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(data)
                print(f"✅ Exported {export_format.upper()} data to {filename}")
            except Exception as exc:
                print(f"❌ Export failed: {exc}")
            continue
        if cmd == "report":
            report = performance_profiler.generate_performance_report()
            if "error" in report:
                print(f"❌ {report['error']}")
                continue
            summary = report["executive_summary"]
            print(f"📊 Processed {summary['total_queries_processed']} queries")
            print(f"✅ Success rate: {summary['success_rate_percent']}% | Cache hit rate: {summary['cache_hit_rate_percent']}%")
            print(f"⚡ Avg response time: {summary['average_response_time_ms']}ms")
            html_content = performance_profiler.generate_html_report(report)
            filename = f"final_rag_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(html_content)
            print(f"📝 Saved HTML report to {filename}")
            continue

        t0 = time.perf_counter()
        out = pipeline.handle(user_input)
        total_time += (time.perf_counter() - t0) * 1000
        total_queries += 1

        timings = out.get("timings_ms", {})
        provider = model_config.get_provider()
        model_name = model_config.get_main_model()

        print("=" * 80)
        print(f"🔍 Processing: {user_input}")
        print(f"-- Category: {out.get('category')} | Intent: {out.get('intent')} | Cached: {out.get('cached')} | NLP: conf={out.get('nlp_metrics', {}).get('confidence', 0):.2f}")
        if "tools_used" in out:
            print(f"-- Tools Used: {out['tools_used']}")
        if "answer_stream" in out:
            print(f"-- Answer Stream: {out['answer_stream']}")

        print()
        print(f"🤖 Assistant: {out.get('answer')}")
        print()
        print("⏱️  Timing Breakdown:")
        for key, value in timings.items():
            print(f"   {key:22s} {value:7.1f} ms")
        print("=" * 80)

        performance_profiler.record_query(user_input, out, provider, model_name)

    if total_queries:
        print("\n📈 Session Summary:")
        print(f"   Queries processed: {total_queries}")
        print(f"   Avg latency: {total_time / total_queries:.1f} ms")


__all__ = ["EnhancedPipeline", "demo"]
