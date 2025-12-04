"""Lightweight FAQ search client against the Qdrant-backed FAQ collection."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Any, Dict, List, Optional

from Hybrid_RAG.models import FilterState
from Hybrid_RAG.vector_store import VectorStore
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class FaqSearchClient:
    """Hybrid (dense + sparse) search helper for the FAQ collection."""

    def __init__(self, collection_name: Optional[str] = None, default_top_k: int = 5):
        self.collection_name = collection_name or os.getenv("FAQ_COLLECTION_NAME", "faq")
        self.default_top_k = max(1, default_top_k)

        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._start_loop, daemon=True)
        self._loop_thread.start()

        self._vector_store = VectorStore(collection_name=self.collection_name)
        self._dense_encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        self._sparse_encoder = SparseTextEmbedding("prithivida/Splade_PP_en_v1")

        self._ready = False
        self._init_error: Optional[str] = None
        try:
            self._run_on_loop(self._vector_store.initialize())
            self._warmup()
            self._ready = True
        except Exception as exc:  # pragma: no cover - defensive path
            self._init_error = str(exc)
            logger.warning(
                "FAQ search initialization failed for collection=%s error=%s",
                self.collection_name,
                exc,
            )

    def _start_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_on_loop(self, coro):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result()

    def _warmup(self) -> None:
        """Prime encoders to avoid first-token latency spikes."""
        try:
            self._dense_encoder.encode("warmup", show_progress_bar=False)
            list(self._sparse_encoder.embed(["warmup"]))
        except Exception:
            pass

    @property
    def is_ready(self) -> bool:
        return self._ready

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return FAQ passages ordered by hybrid relevance."""
        if not query or not self._ready:
            return []

        dense_vector = self._dense_encoder.encode(query).tolist()
        sparse_result = list(self._sparse_encoder.embed([query]))[0]
        sparse_vector = {
            "indices": sparse_result.indices.tolist(),
            "values": sparse_result.values.tolist(),
        }

        limit = max(1, top_k or self.default_top_k)
        try:
            results = self._run_on_loop(
                self._vector_store.hybrid_search(
                    dense_vector,
                    sparse_vector,
                    FilterState(),
                    limit=limit,
                )
            )
        except Exception as exc:  # pragma: no cover - defensive path
            logger.warning(
                "FAQ search failed collection=%s error=%s", self.collection_name, exc
            )
            return []

        normalized: List[Dict[str, Any]] = []
        for res in results:
            meta = res.metadata or {}
            normalized.append(
                {
                    "id": str(res.id),
                    "score": float(res.score),
                    "text": res.content or meta.get("content") or "",
                    "question": meta.get("question") or meta.get("title"),
                    "answer": meta.get("answer"),
                    "source": meta.get("source") or "faq",
                    "metadata": meta,
                }
            )
        return normalized


__all__ = ["FaqSearchClient"]
