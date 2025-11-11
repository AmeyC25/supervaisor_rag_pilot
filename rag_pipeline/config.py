"""Central configuration and runtime model management."""

from __future__ import annotations

import logging
import os

# ---- Config: models & thresholds ----
MODEL_EMBED = "text-embedding-3-small"
MODEL_SMALL = "gpt-4o-mini"
MODEL_MAIN = "gpt-4o"
MODEL_AUDIO = "gpt-4o-audio-preview"
MODEL_SUMMARY = MODEL_SMALL

USE_UNIFIED_CONTROLLER = os.getenv("USE_UNIFIED_CONTROLLER", "false").lower() == "true"

# Feature flag: Enable/disable clarification questions for category-based preferences
# Set to "true" to enable 3 clarification questions per category
# Set to "false" to disable and search directly without clarification
ENABLE_CLARIFICATION_QUESTIONS = os.getenv("ENABLE_CLARIFICATION_QUESTIONS", "false").lower() == "true"

MAX_PROMPT_TOKENS = 4096
SUMMARIZE_THRESHOLD_TOKENS = 1024
RAW_TURNS_KEPT = 5

CACHE_COSINE_THRESHOLD = 0.85
CACHE_TTL_SECONDS = 14 * 24 * 3600

# Product retrieval: Set to 15 to ensure canvas can display 10+ products
TOPK_RETRIEVE = 15
TOPK_PASSAGES = 3

# Pipeline logging level (default suppresses debug chatter during normal runs)
_PIPELINE_LOG_LEVEL_NAME = os.getenv("PIPELINE_LOG_LEVEL", "INFO").upper()
PIPELINE_LOG_LEVEL = getattr(logging, _PIPELINE_LOG_LEVEL_NAME, logging.INFO)


class ModelConfig:
    """Runtime-configurable primary model routing."""

    def __init__(self):
        self.main_provider = "openai"
        self.main_model = MODEL_MAIN

    def get_main_model(self) -> str:
        """Get the current main model identifier."""
        return self.main_model

    def get_provider(self) -> str:
        """Get current provider."""
        return self.main_provider

    def get_info(self) -> dict:
        """Get current configuration info."""
        return {
            "provider": self.main_provider,
            "current_model": self.get_main_model(),
        }


# Shared instance for the application
model_config = ModelConfig()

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
    "USE_UNIFIED_CONTROLLER",
    "ENABLE_CLARIFICATION_QUESTIONS",
    "ModelConfig",
    "model_config",
]
