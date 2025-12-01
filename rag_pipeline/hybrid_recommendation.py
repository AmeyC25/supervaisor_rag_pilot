"""Adapter to use the Hybrid_RAG engine as a drop-in recommendation system."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any, Dict, List, Optional

from Hybrid_RAG.rag_engine import RAGEngine
from Hybrid_RAG.models import SearchRequest, SearchResult


def _safe_list(value: Any) -> List[Any]:
    """Ensure list payloads stay lists even if serialized as JSON strings."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            return [value]
    return [value] if value not in (None, "") else []


# def _normalize_category(value: Optional[str]) -> Optional[str]:
#     if not value:
#         return None
#     lowered = value.strip().lower()
#     replacements = {
#         "hair": "haircare",
#         "hair care": "haircare",
#         "hair-care": "haircare",
#         "hair_care": "haircare",
#         "skin": "skincare",
#         "skin care": "skincare",
#         "skin-care": "skincare",
#         "skin_care": "skincare",
#         "fragrances": "fragrance",
#         "perfumes": "fragrance",
#         "cosmetics": "makeup",
#         "beauty": "makeup",
#     }
#     return replacements.get(lowered, lowered.replace(" ", "_"))


class HybridRecommendationSystem:
    """Qdrant-backed hybrid (dense + sparse) recommendation wrapper (stateless per query)."""

    def __init__(
        self,
        *,
        default_top_k: int = 10,
    ):
        # History/session awareness is disabled; every query is fresh.
        self.default_top_k = max(1, default_top_k)
        self._engine = RAGEngine(enable_history=False)
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._start_loop, daemon=True)
        self._loop_thread.start()
        # Initialize vector store once on the background loop
        # self._run_on_loop(self._engine.initialize())

    def _start_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_on_loop(self, coro):
        """Run a coroutine on the dedicated loop and return the result."""
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result()

    @staticmethod
    def _normalize_product(result: SearchResult) -> Dict[str, Any]:
        payload = dict(result.metadata or {})
        # category_norm = _normalize_category(payload.get("category"))
        product: Dict[str, Any] = {
            **payload,
            "id": str(result.id),
            "sku": payload.get("sku") or str(result.id),
            "score": result.score,
            "title": payload.get("title") or payload.get("name"),
            "name": payload.get("title") or payload.get("name"),
            "brand": payload.get("brand"),
            "category": payload.get("category"),
            "product_type": payload.get("product_type") or payload.get("subcategory"),
            "buy_link": payload.get("buy_link"),
            "image": payload.get("image"),
            "content": payload.get("content") or result.content,
            "price": payload.get("price"),
            "rating": payload.get("rating"),
            "rating_count": payload.get("rating_count"),
        }
        if "tags" in payload:
            product["tags"] = _safe_list(payload["tags"])
        if "features" in payload:
            product["features"] = _safe_list(payload["features"])
        return product

    def get_recommendations(
        self,
        user_query: str,
        num_recommendations: int = 5,
        fast_mode: bool = False,  # kept for interface parity
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return hybrid search results aligned to the existing recommender interface."""
        top_k = max(1, num_recommendations or self.default_top_k)

        request = SearchRequest(query=user_query, conversation_id="default", top_k=top_k)
        try:
            results = self._run_on_loop(self._engine.search(request))
        except Exception as exc:  # pragma: no cover - defensive path
            print(f"[ERROR] Hybrid RAG recommendation error: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()
            return {
                "success": False,
                "message": str(exc),
                "query": user_query,
            }

        products = [self._normalize_product(r) for r in results]
        if category:
            cat_lower = category.lower()
            products = [
                p for p in products if str(p.get("category") or "").lower() == cat_lower
            ]

        return {
            "success": True,
            "query": user_query,
            "recommendations": products[:top_k],
            "per_query_results": [
                {"query": user_query, "recommendations": products}
            ],
        }

    def get_product_info(self, sku: str) -> Dict[str, Any]:
        """Fetch a single product by SKU/id from Qdrant."""
        if not sku:
            return {"success": False, "message": "SKU is required"}

        async def _fetch():
            ids = [int(sku)] if str(sku).isdigit() else [str(sku)]
            points = await self._engine.vector_store.client.retrieve(
                collection_name=self._engine.vector_store.collection_name,
                ids=ids,
                with_payload=True,
            )
            return points[0] if points else None

        try:
            point = self._run_on_loop(_fetch())
        except Exception as exc:  # pragma: no cover - defensive path
            return {"success": False, "message": str(exc)}

        if not point:
            return {"success": False, "message": f"Product with SKU {sku} not found"}

        payload = point.payload or {}
        result = SearchResult(
            id=str(point.id),
            content=payload.get("content", ""),
            score=1.0,
            metadata=payload,
        )
        return {"success": True, "product": self._normalize_product(result)}
