"""Vector index built on Ollama embeddings."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from enhanced_knowledge_base import ProductDoc

from .providers import ollama


@dataclass
class Doc:
    id: str
    text: str
    meta: Dict[str, Any]


class EnhancedVectorIndex:
    """Simple in-memory embedding index tailored to ProductDoc metadata."""

    def __init__(self, embed_model: str):
        self.model = embed_model
        self.docs: List[Doc] = []
        self.mat: Optional[np.ndarray] = None

    def add_product_docs(self, product_docs: List[ProductDoc]):
        """Convert ProductDoc objects to Doc objects and add them."""
        for pdoc in product_docs:
            content_parts = [
                f"PRODUCT: {pdoc.title}",
                f"BRAND: {pdoc.brand.title()}",
                f"MODEL: {pdoc.model.replace('_', ' ').title()}",
                f"CATEGORY: {pdoc.category}",
                f"PRICE: ${pdoc.price}" if pdoc.price > 0 else "",
                f"RATING: {pdoc.rating}/5 stars" if pdoc.rating > 0 else "",
                f"TAGS: {', '.join(pdoc.tags)}",
                "",
                pdoc.content,
            ]

            full_content = "\n".join(filter(None, content_parts))

            doc = Doc(
                id=pdoc.id,
                text=full_content,
                meta={
                    "category": pdoc.category,
                    "brand": pdoc.brand,
                    "model": pdoc.model,
                    "price": pdoc.price,
                    "rating": pdoc.rating,
                    "tags": pdoc.tags,
                    **pdoc.metadata,
                },
            )
            self.docs.append(doc)

    def build(self):
        """Build embeddings using Ollama API."""
        t0 = time.perf_counter()
        embs = []
        for doc in self.docs:
            embedding = ollama.embeddings(
                model=self.model,
                prompt=doc.text,
                keep_alive="30m",
                options={"num_gpu_layers": 9999},
            )["embedding"]
            embs.append(np.array(embedding, dtype=np.float32))
        self.mat = np.vstack(embs) if embs else np.zeros((0, 1), dtype=np.float32)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"[hybrid_index] built {len(self.docs)} docs in {elapsed:.1f} ms with Ollama model='{self.model}'")

    def search(self, query: str, filters: Dict[str, Any], topk: int) -> List[Tuple[Doc, float]]:
        assert self.mat is not None, "Index not built"

        qe = np.array(
            ollama.embeddings(
                model=self.model,
                prompt=query,
                keep_alive="30m",
                options={"num_gpu_layers": 9999},
            )["embedding"],
            dtype=np.float32,
        )

        sims = np.dot(self.mat, qe) / (np.linalg.norm(self.mat, axis=1) * np.linalg.norm(qe) + 1e-9)

        mask = np.ones(len(self.docs), dtype=bool)
        for key, value in (filters or {}).items():
            if key == "category":
                mask &= np.array([doc.meta.get("category", "") == value for doc in self.docs], dtype=bool)
            elif key == "brand":
                mask &= np.array([value.lower() in doc.meta.get("brand", "").lower() for doc in self.docs], dtype=bool)
            elif key == "model":
                mask &= np.array([value.lower() in doc.meta.get("model", "").lower() for doc in self.docs], dtype=bool)

        idxs = np.argsort(-sims)
        results: List[Tuple[Doc, float]] = []
        for idx in idxs:
            if not mask[idx]:
                continue
            results.append((self.docs[idx], float(sims[idx])))
            if len(results) >= topk:
                break
        return results


__all__ = ["Doc", "EnhancedVectorIndex"]
