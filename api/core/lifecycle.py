from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI

from enhanced_knowledge_base import create_comprehensive_knowledge_base
from rag_pipeline.cache import SemanticCache
from rag_pipeline.config import MODEL_EMBED
from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.knowledge import load_product_docs_from_json
from rag_pipeline.memory import Memory
from rag_pipeline.pipeline import EnhancedPipeline
from telemetry.event_logger import event_logger

from ..helpers import kokoro_readiness_check
from ..schemas import AppState, StoreJSON
from ..session_manager import SessionStore

load_dotenv()

if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-server")

state = AppState()
RAG_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rag-worker")
AUDIO_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio-worker")


def _env_float(name: str, default: float, *, min_v: float, max_v: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid float for %s=%r; using default %.2f", name, raw, default)
        return default
    if val < min_v or val > max_v:
        logger.warning("%s out of range [%s, %s]; clamping to %.2f", name, min_v, max_v, default)
    return max(min_v, min(max_v, val))


def _env_int(name: str, default: int, *, min_v: int, max_v: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid int for %s=%r; using default %d", name, raw, default)
        return default
    if val < min_v or val > max_v:
        logger.warning("%s out of range [%s, %s]; clamping to %d", name, min_v, max_v, default)
    return max(min_v, min(max_v, val))


SILERO_SENSITIVITY = _env_float("STT_SILERO_SENSITIVITY", 0.25, min_v=0.0, max_v=1.0)
WEBRTC_SENSITIVITY = _env_int("STT_WEBRTC_SENSITIVITY", 3, min_v=0, max_v=3)
MIN_GAP_BETWEEN_RECORDINGS = _env_float("STT_MIN_GAP_BETWEEN_RECORDINGS", 0.6, min_v=0.0, max_v=5.0)
logger.info(
    "STT VAD tuned: silero_sensitivity=%.2f, webrtc_sensitivity=%d, min_gap_between_recordings=%.2f",
    SILERO_SENSITIVITY,
    WEBRTC_SENSITIVITY,
    MIN_GAP_BETWEEN_RECORDINGS,
)

ACK_MESSAGES = [
    "Understood.",
    "I see.",
    "Got it.",
    "Heard you.",
    "Noted.",
    "Copy that.",
    "gimme a second, Okay.",
    "I'm on it.",
    "Okay.",
    "Alright.",
    "I see what you mean.",
]

_PRESERVE_LOGS_ON_START = os.getenv("PRESERVE_LOGS_ON_START", "false").lower() in {"1", "true", "yes"}
if not _PRESERVE_LOGS_ON_START:
    cleared = event_logger.clear_logs()
    logger.info("Cleared %d telemetry log entries on startup", cleared)
else:
    logger.info("Preserving telemetry logs on startup (PRESERVE_LOGS_ON_START=true)")


class SessionPipelines(TypedDict):
    rag_pipeline: EnhancedPipeline


def build_shared_index() -> EnhancedVectorIndex:
    """Loads and builds the RAG vector index."""
    logger.info("Starting to build shared RAG index...")
    index = EnhancedVectorIndex(MODEL_EMBED)

    root_dir = os.path.dirname(os.path.abspath(__file__))
    product_json_path = os.path.join(root_dir, "..", "..", "product.json")

    if not os.path.exists(product_json_path):
        logger.error("product.json not found at %s for RAG", product_json_path)
        logger.info("Using built-in demo dataset for RAG.")
        product_docs = create_comprehensive_knowledge_base()
    else:
        logger.info("Loading RAG docs from %s", product_json_path)
        product_docs = load_product_docs_from_json(product_json_path)

    if not product_docs:
        raise RuntimeError("No product documents found for RAG index.")

    index.add_product_docs(product_docs)
    index.build()
    logger.info("Shared RAG index built with %d documents.", len(product_docs))
    return index


def load_store_json() -> StoreJSON:
    """Loads the product.json data."""
    root_dir = os.path.dirname(os.path.abspath(__file__))
    product_json_path = os.path.join(root_dir, "..", "..", "product.json")

    store_data: StoreJSON = {}
    if os.path.exists(product_json_path):
        logger.info("Loading StoreJSON from %s", product_json_path)
        with open(product_json_path, "r", encoding="utf-8") as f:
            store_data = json.load(f)
        logger.info("Loaded %d products from JSON.", len(store_data.get("products", [])))
    else:
        logger.error("product.json not found at %s", product_json_path)
        raise FileNotFoundError(f"product.json not found at {product_json_path}")

    return store_data


def pipeline_factory() -> SessionPipelines:
    """Factory to create new RAG pipelines for a session."""
    assert state.store_json is not None, "Store JSON not initialized"
    assert state.shared_index is not None, "Shared RAG index not initialized"

    rag_cache = SemanticCache()
    rag_memory = Memory()
    rag_pipeline = EnhancedPipeline(state.shared_index, rag_cache, rag_memory)

    return {"rag_pipeline": rag_pipeline}


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # Load RAG index
    state.shared_index = build_shared_index()

    # Load store JSON for CanvasAgent
    state.store_json = load_store_json()

    # Session store will now create sessions with pipelines
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)

    asyncio.get_running_loop().call_later(0.1, kokoro_readiness_check)

    yield

    state.shared_index = None
    state.store_json = None
    state.session_store = None
    with contextlib.suppress(Exception):
        RAG_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    with contextlib.suppress(Exception):
        AUDIO_EXECUTOR.shutdown(wait=False, cancel_futures=True)
