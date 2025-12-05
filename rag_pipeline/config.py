"""Central configuration and runtime model management."""

from __future__ import annotations

import logging
import os

# ---- Config: models & thresholds ----
MODEL_EMBED = "text-embedding-3-small"
MODEL_RESPONSE = os.getenv("MODEL_RESPONSE", "ministral-3:14b")  # final streaming model (Ollama)
FAQ_LLM = MODEL_RESPONSE
FALLBACK_FAQ_LLM = os.getenv("FALLBACK_FAQ_LLM", "gpt-5.1")
MODEL_ROUTER = os.getenv("MODEL_ROUTER", "gpt-oss:20b")
# MODEL_CANVAS = os.getenv("MODEL_CANVAS", "gpt-5-nano")
MODEL_CANVAS = os.getenv("MODEL_CANVAS", "gpt-oss:20b")
ROUTER_TIMEOUT = float(os.getenv("ROUTER_TIMEOUT", "3"))

# Memory and context management
MAX_PROMPT_TOKENS = 4096
SUMMARIZE_THRESHOLD_TOKENS = 1024
RAW_TURNS_KEPT = 5
HISTORY_QUEUE_LENGTH = int(os.getenv("HISTORY_QUEUE_LENGTH", "8"))

# Caching configuration
CACHE_COSINE_THRESHOLD = 0.85
CACHE_TTL_SECONDS = 14 * 24 * 3600  # 14 days

# Product retrieval: Set to 15 to ensure canvas can display 10+ products
TOPK_RETRIEVE = 15
TOPK_PASSAGES = 3

# Pipeline logging level (default suppresses debug chatter during normal runs)
_PIPELINE_LOG_LEVEL_NAME = os.getenv("PIPELINE_LOG_LEVEL", "INFO").upper()
PIPELINE_LOG_LEVEL = getattr(logging, _PIPELINE_LOG_LEVEL_NAME, logging.INFO)

__all__ = [
    "MODEL_EMBED",
    "MODEL_RESPONSE",
    "FAQ_LLM",
    "FALLBACK_FAQ_LLM",
    "MODEL_ROUTER",
    "ROUTER_TIMEOUT",
    "MAX_PROMPT_TOKENS",
    "SUMMARIZE_THRESHOLD_TOKENS",
    "RAW_TURNS_KEPT",
    "HISTORY_QUEUE_LENGTH",
    "CACHE_COSINE_THRESHOLD",
    "CACHE_TTL_SECONDS",
    "TOPK_RETRIEVE",
    "TOPK_PASSAGES",
    "PIPELINE_LOG_LEVEL",
]
