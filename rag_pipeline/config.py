"""Central configuration and runtime model management."""

from __future__ import annotations

import logging
import os

# ---- Config: models & thresholds ----
MODEL_EMBED = "text-embedding-3-small"
MODEL_SMALL = "gpt-4o-mini"
MODEL_MAIN = "gpt-4o-audio-preview"
MODEL_AUDIO = "gpt-4o-audio-preview"
MODEL_SUMMARY = MODEL_SMALL

# Memory and context management
MAX_PROMPT_TOKENS = 4096
SUMMARIZE_THRESHOLD_TOKENS = 1024
RAW_TURNS_KEPT = 5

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
    "MODEL_SMALL",
    "MODEL_MAIN",
    "MODEL_SUMMARY",
    "MODEL_AUDIO",
    "MAX_PROMPT_TOKENS",
    "SUMMARIZE_THRESHOLD_TOKENS",
    "RAW_TURNS_KEPT",
    "CACHE_COSINE_THRESHOLD",
    "CACHE_TTL_SECONDS",
    "TOPK_RETRIEVE",
    "TOPK_PASSAGES",
    "PIPELINE_LOG_LEVEL",
]
