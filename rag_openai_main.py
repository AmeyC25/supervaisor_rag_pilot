#!/usr/bin/env python3
"""Enhanced RAG pipeline entrypoint (modular edition)."""

from __future__ import annotations

from rag_pipeline import (
    CACHE_COSINE_THRESHOLD,
    CACHE_TTL_SECONDS,
    EnhancedPipeline,
    EnhancedVectorIndex,
    Memory,
    MODEL_EMBED,
    MODEL_MAIN,
    MODEL_SMALL,
    MAX_PROMPT_TOKENS,
    RAW_TURNS_KEPT,
    SUMMARIZE_THRESHOLD_TOKENS,
    TOPK_PASSAGES,
    TOPK_RETRIEVE,
    build_professional_answer_prompt,
    classify_category_nlp,
    classify_intent,
    demo,
    detect_entity,
    get_professional_system_prompt,
    llm_generate,
    llm_generate_with_tools,
    load_product_docs_from_json,
    model_config,
    performance_profiler,
    semantic_context_manager,
    summarize_text,
    tool_executor,
    tool_registry,
    SemanticCache,
)

__all__ = [
    "EnhancedPipeline",
    "EnhancedVectorIndex",
    "SemanticCache",
    "Memory",
    "model_config",
    "semantic_context_manager",
    "tool_registry",
    "tool_executor",
    "performance_profiler",
    "load_product_docs_from_json",
    "build_professional_answer_prompt",
    "get_professional_system_prompt",
    "llm_generate_with_tools",
    "llm_generate",
    "summarize_text",
    "classify_category_nlp",
    "classify_intent",
    "detect_entity",
    "MODEL_EMBED",
    "MODEL_MAIN",
    "MODEL_SMALL",
    "MAX_PROMPT_TOKENS",
    "SUMMARIZE_THRESHOLD_TOKENS",
    "RAW_TURNS_KEPT",
    "CACHE_COSINE_THRESHOLD",
    "CACHE_TTL_SECONDS",
    "TOPK_RETRIEVE",
    "TOPK_PASSAGES",
    "demo",
]


if __name__ == "__main__":
    demo()
