"""Central configuration and runtime model management."""

from __future__ import annotations

import logging
import os

# Shared defaults for OpenAI-compatible VLLM deployments
DEFAULT_VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
DEFAULT_OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# ---- Config: models & thresholds ----
MODEL_EMBED = os.getenv("MODEL_EMBED", "text-embedding-3-small")
MODEL_EMBED_BASE_URL = os.getenv("MODEL_EMBED_BASE_URL", DEFAULT_VLLM_BASE_URL)

# MODEL_RESPONSE = os.getenv("MODEL_RESPONSE", "qwen3-4b-instruct")
# MODEL_RESPONSE_BASE_URL = os.getenv("MODEL_RESPONSE_BASE_URL", 'http://127.0.0.1:8001/v1')
MODEL_RESPONSE = os.getenv("MODEL_RESPONSE", "gpt-oss-20b")
MODEL_RESPONSE_BASE_URL = os.getenv("MODEL_RESPONSE_BASE_URL", 'http://127.0.0.1:8000/v1')


FAQ_LLM = os.getenv("FAQ_LLM", MODEL_RESPONSE)
FAQ_LLM_BASE_URL = os.getenv("FAQ_LLM_BASE_URL", MODEL_RESPONSE_BASE_URL)

FALLBACK_FAQ_LLM = os.getenv("FALLBACK_FAQ_LLM", "gpt-5.1")
FALLBACK_FAQ_LLM_BASE_URL = os.getenv("FALLBACK_FAQ_LLM_BASE_URL", DEFAULT_OPENAI_BASE_URL)

MODEL_ROUTER = os.getenv("MODEL_ROUTER", "gpt-oss-20b")
MODEL_ROUTER_BASE_URL = os.getenv("MODEL_ROUTER_BASE_URL", DEFAULT_VLLM_BASE_URL)

# MODEL_CANVAS = os.getenv("MODEL_CANVAS", "gpt-5-nano")
MODEL_CANVAS = os.getenv("MODEL_CANVAS", "gpt-oss-20b")
MODEL_CANVAS_BASE_URL = os.getenv("MODEL_CANVAS_BASE_URL", DEFAULT_VLLM_BASE_URL)
ROUTER_TIMEOUT = float(os.getenv("ROUTER_TIMEOUT", "6"))

# Memory and context management
MAX_PROMPT_TOKENS = 4096
SUMMARIZE_THRESHOLD_TOKENS = 1024
RAW_TURNS_KEPT = 5
HISTORY_QUEUE_LENGTH = int(os.getenv("HISTORY_QUEUE_LENGTH", "16"))
SUMMARY_BUFFER_TURNS = max(0, int(os.getenv("SUMMARY_BUFFER_TURNS", "3")))
CANVAS_HISTORY_LENGTH = int(os.getenv("CANVAS_HISTORY_LENGTH", "5"))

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
    "MODEL_EMBED_BASE_URL",
    "MODEL_RESPONSE",
    "MODEL_RESPONSE_BASE_URL",
    "FAQ_LLM",
    "FAQ_LLM_BASE_URL",
    "FALLBACK_FAQ_LLM",
    "FALLBACK_FAQ_LLM_BASE_URL",
    "MODEL_ROUTER",
    "MODEL_ROUTER_BASE_URL",
    "ROUTER_TIMEOUT",
    "MODEL_CANVAS",
    "MODEL_CANVAS_BASE_URL",
    "MAX_PROMPT_TOKENS",
    "SUMMARIZE_THRESHOLD_TOKENS",
    "RAW_TURNS_KEPT",
    "HISTORY_QUEUE_LENGTH",
    "SUMMARY_BUFFER_TURNS",
    "CANVAS_HISTORY_LENGTH",
    "CACHE_COSINE_THRESHOLD",
    "CACHE_TTL_SECONDS",
    "TOPK_RETRIEVE",
    "TOPK_PASSAGES",
    "PIPELINE_LOG_LEVEL",
]
