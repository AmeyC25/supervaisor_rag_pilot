"""Vector index built on OpenAI embeddings."""

from __future__ import annotations

import hashlib
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from enhanced_knowledge_base import ProductDoc

from .local_embeddings import embed_text, embed_texts
from .providers import openai_client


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
        self.cache_dir = Path(__file__).resolve().parent / ".." / "cache"
        self.cache_dir.mkdir(exist_ok=True)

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
                    "title": pdoc.title,
                    "category": pdoc.category,
                    "subcategory": pdoc.subcategory,
                    "brand": pdoc.brand,
                    "model": pdoc.model,
                    "price": pdoc.price,
                    "rating": pdoc.rating,
                    "tags": pdoc.tags,
                    "product_type": pdoc.metadata.get("product_type"),
                    **pdoc.metadata,
                },
            )
            self.docs.append(doc)

    def _cache_key(self) -> Path:
        """Generate a stable cache key based on model and document content."""
        # Create a stable hash from document content
        content_parts = []
        for doc in sorted(self.docs, key=lambda d: d.id):  # Sort by ID for stability
            content_parts.append(f"{doc.id}:{doc.text[:100]}")  # Use first 100 chars
        
        content_str = "||".join(content_parts)
        content_hash = hashlib.md5(f"{self.model}:{content_str}".encode()).hexdigest()
        
        return self.cache_dir / f"index_{content_hash}.embeddings.pkl"

    def build(self):
        """Build embeddings and persist them for reuse.

        Robust cache reuse: prefer matching by exact document IDs and model to avoid
        regenerating embeddings when the dataset hasn't changed.
        """
        t0 = time.perf_counter()
        embs: List[np.ndarray] = []
        texts_to_embed = [doc.text for doc in self.docs]
        current_doc_ids = [doc.id for doc in self.docs]
        cache_file = self._cache_key()

        cached = None
        cache_hit = False
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as handle:
                    cached = pickle.load(handle)
                    print(f"📦 Found cached embeddings: {cache_file.name}")
            except Exception as e:
                print(f"⚠️  Failed to load cache: {e}")
                cached = None

        # Robust validation: prefer exact doc ID match, fallback to legacy length-only check
        cached_doc_ids = (cached or {}).get("doc_ids") if cached else None
        if (
            cached
            and cached.get("model") == self.model
            and (
                (isinstance(cached_doc_ids, list) and cached_doc_ids == current_doc_ids)
                or (cached_doc_ids is None and len(cached.get("embeddings", [])) == len(texts_to_embed))
            )
        ):
            embs = [np.array(vec, dtype=np.float32) for vec in cached.get("embeddings", [])]
            cache_hit = True
            print(f"✅ Reusing cached embeddings for {len(embs)} documents")
        else:
            if texts_to_embed:
                print(f"🔄 Generating new embeddings for {len(texts_to_embed)} documents...")
                source = "local embeddings"
                local_vectors = embed_texts(texts_to_embed)
                if local_vectors is not None:
                    embs = [np.array(vec, dtype=np.float32) for vec in local_vectors]
                else:
                    res = openai_client.embeddings.create(input=texts_to_embed, model=self.model)
                    for i, _ in enumerate(self.docs):
                        embs.append(np.array(res.data[i].embedding, dtype=np.float32))
                    source = f"OpenAI model '{self.model}'"
                try:
                    with open(cache_file, "wb") as handle:
                        pickle.dump(
                            {
                                "model": self.model,
                                "embeddings": [e.tolist() for e in embs],
                                "doc_ids": current_doc_ids,
                            },
                            handle,
                        )
                    print(f"💾 Cached embeddings saved to: {cache_file.name}")
                except Exception as e:
                    print(f"⚠️  Failed to save cache: {e}")
                else:
                    print(f"   ↳ Embedded via {source}")

        self.mat = np.vstack(embs) if embs else np.zeros((0, 1), dtype=np.float32)
        elapsed = (time.perf_counter() - t0) * 1000
        status = "from cache" if cache_hit else "newly generated"
        print(f"[hybrid_index] built {len(self.docs)} docs in {elapsed:.1f} ms ({status})")

    def search(self, query: str, filters: Dict[str, Any], topk: int) -> List[Tuple[Doc, float]]:
        assert self.mat is not None, "Index not built"

        qe = embed_text(query)
        if qe is not None:
            qe = np.array(qe, dtype=np.float32)
        else:
            res = openai_client.embeddings.create(input=[query], model=self.model)
            qe = np.array(res.data[0].embedding, dtype=np.float32)

        sims = np.dot(self.mat, qe) / (np.linalg.norm(self.mat, axis=1) * np.linalg.norm(qe) + 1e-9)

        mask = np.ones(len(self.docs), dtype=bool)
        for key, value in (filters or {}).items():
            if key == "category":
                mask &= np.array([doc.meta.get("category", "") == value for doc in self.docs], dtype=bool)
            elif key == "product_type":
                mask &= np.array([doc.meta.get("product_type", "") == value for doc in self.docs], dtype=bool)
            elif key == "brand":
                mask &= np.array([value.lower() in doc.meta.get("brand", "").lower() for doc in self.docs], dtype=bool)
            elif key == "model":
                mask &= np.array([value.lower() in doc.meta.get("model", "").lower() for doc in self.docs], dtype=bool)
            elif key == "doc_id":
                mask &= np.array([doc.id == value for doc in self.docs], dtype=bool)
            elif key == "tags":
                required_tags = {tag.lower() for tag in (value if isinstance(value, list) else [value])}
                mask &= np.array(
                    [required_tags.issubset({t.lower() for t in doc.meta.get("tags", [])}) for doc in self.docs],
                    dtype=bool,
                )
            elif key == "any_tag":
                candidate_tags = {tag.lower() for tag in (value if isinstance(value, list) else [value])}
                mask &= np.array(
                    [bool(candidate_tags & {t.lower() for t in doc.meta.get("tags", [])}) for doc in self.docs],
                    dtype=bool,
                )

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
