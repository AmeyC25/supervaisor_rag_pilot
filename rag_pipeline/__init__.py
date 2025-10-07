"""Modular RAG pipeline components."""

from .config import (  # noqa: F401
    MODEL_EMBED,
    MODEL_SMALL,
    OPENAI_MAIN_MODEL,
    OLLAMA_MAIN_MODEL,
    DEFAULT_MAIN_PROVIDER,
    MAX_PROMPT_TOKENS,
    SUMMARIZE_THRESHOLD_TOKENS,
    RAW_TURNS_KEPT,
    CACHE_COSINE_THRESHOLD,
    CACHE_TTL_SECONDS,
    TOPK_RETRIEVE,
    TOPK_PASSAGES,
    ModelConfig,
    model_config,
)

from .knowledge import load_product_docs_from_json  # noqa: F401
from .tools import tool_registry, tool_executor  # noqa: F401
from .semantic import (  # noqa: F401
    semantic_context_manager,
    classify_category_nlp,
    classify_intent,
    detect_entity,
    is_continuation_request,
    is_topic_switch,
)
from .cache import SemanticCache  # noqa: F401
from .memory import Memory  # noqa: F401
from .index import EnhancedVectorIndex  # noqa: F401
from .llm import llm_generate_with_tools, llm_generate, summarize_text  # noqa: F401
from .prompts import build_professional_answer_prompt, get_professional_system_prompt  # noqa: F401
from .performance import performance_profiler  # noqa: F401
from .pipeline import EnhancedPipeline, demo  # noqa: F401
from .providers import openai_client, ollama  # noqa: F401
