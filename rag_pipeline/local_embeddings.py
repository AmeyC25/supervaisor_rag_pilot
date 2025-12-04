"""Shared helpers for local SentenceTransformer embeddings."""

from __future__ import annotations

import os
import threading
from typing import Iterable, Optional
import torch
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - dependency optional
    SentenceTransformer = None  # type: ignore


_EMBEDDER: Optional["SentenceTransformer"] = None
_LOCK = threading.Lock()

DEFAULT_MODEL_ID = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_BATCH = int(os.getenv("LOCAL_EMBED_BATCH", "32"))



def get_embedder() -> Optional["SentenceTransformer"]:
    """Return a cached SentenceTransformer instance if available."""
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER
    if SentenceTransformer is None:
        return None
    with _LOCK:
        if _EMBEDDER is not None:
            return _EMBEDDER
        try:
            _EMBEDDER = SentenceTransformer(DEFAULT_MODEL_ID, device=DEFAULT_DEVICE)
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"⚠️  Local embedding model load failed ({DEFAULT_MODEL_ID}): {exc}")
            _EMBEDDER = None
    return _EMBEDDER


def embed_texts(texts: Iterable[str], *, normalize: bool = True) -> Optional[np.ndarray]:
    """Encode a batch of texts locally, returning float32 vectors."""
    embedder = get_embedder()
    if embedder is None:
        return None
    try:
        vectors = embedder.encode(
            list(texts),
            batch_size=DEFAULT_BATCH,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=True,
        )
        return vectors.astype(np.float32)
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"⚠️  Local embedding encode failed: {exc}")
        return None


def embed_text(text: str, *, normalize: bool = True) -> Optional[np.ndarray]:
    """Encode a single string with the shared local model."""
    if not text:
        return None
    vectors = embed_texts([text], normalize=normalize)
    if vectors is None:
        return None
    return vectors[0]


__all__ = ["get_embedder", "embed_text", "embed_texts", "DEFAULT_MODEL_ID"]
