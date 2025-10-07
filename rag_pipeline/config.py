"""Central configuration and runtime model management."""

from __future__ import annotations

# ---- Config: models & thresholds ----
# Hybrid Models: Switchable main LLM, Ollama for everything else
MODEL_EMBED = "nomic-embed-text"  # Ollama embedding model
MODEL_SMALL = "qwen2.5:1.5b-instruct"  # Ollama model for small tasks

# Main LLM Options (switchable at runtime)
OPENAI_MAIN_MODEL = "gpt-4o-mini"
OLLAMA_MAIN_MODEL = "qwen2.5-coder:7b-instruct"

# Default main LLM provider ("openai" or "ollama")
DEFAULT_MAIN_PROVIDER = "openai"  # OpenAI for tool calling demo

MAX_PROMPT_TOKENS = 800   # Reduced for faster processing
SUMMARIZE_THRESHOLD_TOKENS = 800  # Reduced threshold
RAW_TURNS_KEPT = 2    # Fewer turns for speed

CACHE_COSINE_THRESHOLD = 0.92
CACHE_TTL_SECONDS = 14 * 24 * 3600

TOPK_RETRIEVE = 10   # Reduced for faster retrieval
TOPK_PASSAGES = 3    # Fewer passages for speed


class ModelConfig:
    """Runtime-configurable primary model routing."""

    def __init__(self):
        self.main_provider = DEFAULT_MAIN_PROVIDER
        self.openai_main_model = OPENAI_MAIN_MODEL
        self.ollama_main_model = OLLAMA_MAIN_MODEL

    def get_main_model(self) -> str:
        """Get the current main model identifier."""
        if self.main_provider == "openai":
            return self.openai_main_model
        return self.ollama_main_model

    def switch_to_openai(self, model: str | None = None):
        """Switch main LLM to OpenAI."""
        self.main_provider = "openai"
        if model:
            self.openai_main_model = model
        print(f"🔄 Switched main LLM to OpenAI: {self.openai_main_model}")

    def switch_to_ollama(self, model: str | None = None):
        """Switch main LLM to Ollama."""
        self.main_provider = "ollama"
        if model:
            self.ollama_main_model = model
        print(f"🔄 Switched main LLM to Ollama: {self.ollama_main_model}")

    def get_provider(self) -> str:
        """Get current provider."""
        return self.main_provider

    def get_info(self) -> dict:
        """Get current configuration info."""
        return {
            "provider": self.main_provider,
            "current_model": self.get_main_model(),
            "openai_model": self.openai_main_model,
            "ollama_model": self.ollama_main_model,
        }


# Shared instance for the application
model_config = ModelConfig()

__all__ = [
    "MODEL_EMBED",
    "MODEL_SMALL",
    "OPENAI_MAIN_MODEL",
    "OLLAMA_MAIN_MODEL",
    "DEFAULT_MAIN_PROVIDER",
    "MAX_PROMPT_TOKENS",
    "SUMMARIZE_THRESHOLD_TOKENS",
    "RAW_TURNS_KEPT",
    "CACHE_COSINE_THRESHOLD",
    "CACHE_TTL_SECONDS",
    "TOPK_RETRIEVE",
    "TOPK_PASSAGES",
    "ModelConfig",
    "model_config",
]
