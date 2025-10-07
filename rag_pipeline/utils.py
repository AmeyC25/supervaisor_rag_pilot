"""Utility helpers."""

from __future__ import annotations

import numpy as np


def token_count(text: str) -> int:
    """Very rough token estimator (for budgeting summaries)."""
    if not text:
        return 0
    return int(len(text.split()) * 1.3)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity with small-denominator guard."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


__all__ = ["token_count", "cosine"]
