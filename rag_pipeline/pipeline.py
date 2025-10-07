"""High-level pipeline orchestration and CLI demo."""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

from enhanced_knowledge_base import ProductDoc, create_comprehensive_knowledge_base

from .cache import SemanticCache
from .config import (
    MODEL_EMBED,
    MODEL_SMALL,
    RAW_TURNS_KEPT,
    SUMMARIZE_THRESHOLD_TOKENS,
    TOPK_PASSAGES,
    TOPK_RETRIEVE,
    model_config,
)
from .index import EnhancedVectorIndex
from .knowledge import load_product_docs_from_json
from .llm import llm_generate, llm_generate_with_tools, summarize_text
from .memory import Memory
from .performance import performance_profiler
from .prompts import build_professional_answer_prompt, get_professional_system_prompt
from .providers import ollama
from .semantic import classify_category_nlp, classify_intent, detect_entity
from .tools import tool_registry
from .utils import token_count


MIN_DOC_SIMILARITY = 0.28
NO_KB_ANSWER = (
    "I checked our product knowledge base but couldn’t find anything on that yet. "
    "Feel free to ask about another item or provide more details."
)


class EnhancedPipeline:
    """End-to-end retrieval augmented generation pipeline."""

    def __init__(self, index: EnhancedVectorIndex, cache: SemanticCache, memory: Memory):
        self.index = index
        self.cache = cache
        self.memory = memory

    def handle(self, user_q: str) -> Dict[str, Any]:
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        true_recent_category = self.memory.get_last_user_category()
        cat, confidence, metrics = classify_category_nlp(user_q, self.memory, true_recent_category)
        intent = classify_intent(user_q)
        timings["classification_ms"] = (time.perf_counter() - t0) * 1000

        context_inherited = metrics.get("context_inherited", False)
        recent_category = metrics.get("recent_category")

        t0 = time.perf_counter()
        q_emb = np.array(
            ollama.embeddings(
                model=MODEL_EMBED,
                prompt=user_q,
                keep_alive="30m",
                options={"num_gpu_layers": 9999},
            )["embedding"],
            dtype=np.float32,
        )
        timings["embed_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        cached = self.cache.lookup(cat, q_emb)
        timings["cache_lookup_ms"] = (time.perf_counter() - t0) * 1000
        if cached:
            t_end = time.perf_counter()
            return {
                "category": cat,
                "intent": intent,
                "cached": True,
                "answer": cached,
                "timings_ms": {**timings, "e2e_ms": (t_end - t_start) * 1000},
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
            }

        st = self.memory.get(cat)
        prev_entity = st.last_entity
        ent = detect_entity(user_q, cat)
        self.memory.append_user(cat, user_q, ent)
        st.last_entity = ent

        if prev_entity and ent and prev_entity != ent:
            raw = self.memory.full_text(cat)
            summary, dt = summarize_text(raw, budget_tokens=120)
            timings["episode_summary_ms"] = dt * 1000
            st.rolling_summary = summary

        t0 = time.perf_counter()
        last_k = self.memory.last_k_text(cat, RAW_TURNS_KEPT)
        full = self.memory.full_text(cat)
        use_summary = token_count(full) >= SUMMARIZE_THRESHOLD_TOKENS or (st.rolling_summary is not None)

        summary_time_ms = 0.0
        if use_summary and not st.rolling_summary:
            st.rolling_summary, dt = summarize_text(full, budget_tokens=120)
            summary_time_ms = dt * 1000
        timings["summarizer_ms"] = summary_time_ms
        timings["context_build_ms"] = (time.perf_counter() - t0) * 1000

        if intent == "chitchat":
            system = get_professional_system_prompt(cat, False)
            prompt = build_professional_answer_prompt(st.rolling_summary, last_k, [], user_q, cat)
            answer, gen_dt = llm_generate(MODEL_SMALL, system, prompt, max_tokens=80, is_main_llm=False)
            self.memory.append_assistant(cat, answer)
            self.cache.write(cat, q_emb, user_q, answer)
            t_end = time.perf_counter()
            timings["chitchat_ms"] = gen_dt * 1000
            timings["e2e_ms"] = (t_end - t_start) * 1000
            return {
                "category": cat,
                "intent": intent,
                "cached": False,
                "answer": answer,
                "timings_ms": timings,
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
            }

        filters: Dict[str, Any] = {}
        if cat == "shoe":
            if ent:
                if "pegasus" in ent:
                    filters.update({"brand": "nike", "model": "pegasus"})
                elif "boston" in ent:
                    filters.update({"brand": "adidas", "model": "boston"})
                elif "nike" in ent:
                    filters.update({"brand": "nike"})
                elif "adidas" in ent:
                    filters.update({"brand": "adidas"})
            else:
                filters.update({"category": "shoes"})
        elif cat == "shampoo":
            if ent and "head" in ent:
                filters.update({"brand": "head_and_shoulders"})
            else:
                filters.update({"category": "haircare"})
        elif cat and cat != "general":
            filters.update({"category": cat})

        t0 = time.perf_counter()
        results = self.index.search(user_q, filters, topk=TOPK_RETRIEVE)
        timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000

        top_docs = [doc for (doc, _) in results[:TOPK_PASSAGES]]
        best_score = max((score for (_, score) in results[:TOPK_PASSAGES]), default=0.0)

        if not results or best_score < MIN_DOC_SIMILARITY:
            answer = NO_KB_ANSWER
            self.memory.append_assistant(cat, answer)
            self.cache.write(cat, q_emb, user_q, answer)
            t_end = time.perf_counter()
            timings["e2e_ms"] = (t_end - t_start) * 1000
            return {
                "category": cat,
                "intent": intent,
                "cached": False,
                "filters": filters,
                "docs_used": [],
                "answer": answer,
                "timings_ms": timings,
                "docs_found": len(results),
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
                "tools_used": [],
                "tool_results": [],
                "knowledge_gap": True,
            }

        system = get_professional_system_prompt(cat, bool(top_docs))
        prompt = build_professional_answer_prompt(st.rolling_summary, last_k, top_docs, user_q, cat)

        max_tokens = 500 if len(top_docs) > 2 else 350
        answer, gen_dt, tool_results = llm_generate_with_tools(
            "main",
            system,
            prompt,
            max_tokens=max_tokens,
            is_main_llm=True,
            category=cat,
        )

        self.memory.append_assistant(cat, answer)
        self.cache.write(cat, q_emb, user_q, answer)

        t_end = time.perf_counter()
        timings["main_llm_ms"] = gen_dt * 1000
        timings["e2e_ms"] = (t_end - t_start) * 1000

        return {
            "category": cat,
            "intent": intent,
            "cached": False,
            "filters": filters,
            "docs_used": [doc.id for doc in top_docs],
            "answer": answer,
            "timings_ms": timings,
            "docs_found": len(results),
            "context_inherited": context_inherited,
            "recent_category": recent_category,
            "nlp_metrics": metrics,
            "tools_used": [result["tool_name"] for result in tool_results if result.get("success")],
            "tool_results": tool_results,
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
    print("🚀 Enhanced RAG Chat - Dynamic Model Switching Assistant")
    print("=" * 80)
    config_info = model_config.get_info()
    print(f"🤖 Main LLM: {config_info['current_model']} ({config_info['provider'].upper()})")
    print(f"🔍 Embeddings: {MODEL_EMBED} (Ollama)")
    print(f"⚡ Small Tasks: {MODEL_SMALL} (Ollama)")
    print(f"📚 Knowledge Base: {len(product_docs)} documents from {kb_source}")
    sample_titles = ", ".join(doc.title for doc in product_docs[:3])
    if sample_titles:
        print(f"🛍️ Sample products: {sample_titles}")
    print("\nCommands:")
    print("  'quit' - exit")
    print("  'help' - show examples")
    print("  'stats' - system info")
    print("  'switch openai [model]' - switch to OpenAI (optional model name)")
    print("  'switch ollama [model]' - switch to Ollama (optional model name)")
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
    scenarios=[]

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
            parts = user_input.split(maxsplit=2)
            new_model = parts[2] if len(parts) > 2 else None
            model_config.switch_to_openai(new_model)
            continue
        if cmd.startswith("switch ollama"):
            parts = user_input.split(maxsplit=2)
            new_model = parts[2] if len(parts) > 2 else None
            model_config.switch_to_ollama(new_model)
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
        if "filters" in out:
            print(f"-- Filters Applied: {out['filters']}")
        if "docs_found" in out:
            print(f"-- Documents Found: {out['docs_found']} | Used: {len(out.get('docs_used', []))}")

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
