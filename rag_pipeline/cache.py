"""Semantic cache implementation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import CACHE_COSINE_THRESHOLD, CACHE_TTL_SECONDS
from .utils import cosine


@dataclass
class CacheEntry:
    emb: np.ndarray
    answer: str
    ts: float


class SemanticCache:
    """Simple semantic cache keyed by category."""

    def __init__(self):
        self.store: Dict[str, List[CacheEntry]] = {}

    def _eligible(self, q: str) -> bool:
        q = q.strip().lower()
        for prefix in ("hi", "hello", "ok", "okay", "thanks", "thank", "yo"):
            if q.startswith(prefix):
                return False
        return True

    def lookup(self, cat: str, emb: np.ndarray) -> Optional[str]:
        now = time.time()
        best_sim, best_ans = 0.0, None
        for entry in self.store.get(cat, []):
            if now - entry.ts > CACHE_TTL_SECONDS:
                continue
            sim = cosine(emb, entry.emb)
            if sim > best_sim:
                best_sim, best_ans = sim, entry.answer
        if best_sim >= CACHE_COSINE_THRESHOLD:
            return best_ans
        return None

    def write(self, cat: str, emb: np.ndarray, query: str, answer: str):
        if not self._eligible(query):
            return
        self.store.setdefault(cat, []).append(CacheEntry(emb=emb, answer=answer, ts=time.time()))


__all__ = ["SemanticCache", "CacheEntry"]
