import os
from qdrant_client import AsyncQdrantClient, models
from typing import List, Dict, Any, Tuple, Optional
from .models import SearchResult, FilterState, FilterOp
from .schema_retriever import SchemaRetriever


class VectorStore:
    def __init__(self, collection_name: str = "products", host: str = "localhost"):
        resolved_host = os.getenv("HYBRID_RAG_QDRANT_HOST", host or "localhost")
        resolved_port = int(os.getenv("HYBRID_RAG_QDRANT_PORT", "6333"))
        resolved_collection = os.getenv("HYBRID_RAG_COLLECTION", collection_name)

        self.client = AsyncQdrantClient(host=resolved_host, port=resolved_port)
        self.collection_name = resolved_collection
        self.embedding_dim = 384
        self.schema_retriever = SchemaRetriever(self.client, self.collection_name)

        # Fields that should ALWAYS be hard-filtered (numeric-like)
        # Adjust to match your schema.
        self.numeric_filter_fields = {"price", "rating", "ratings"}

        # How strongly soft matches affect the score
        self.soft_match_weight = 0.5

    async def initialize(self):
        try:
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.embedding_dim,
                    distance=models.Distance.COSINE,
                ),
                sparse_vectors_config={
                    "text_sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams()
                    )
                },
            )
        except Exception as e:
            print(f"Collection exists: {e}")

    async def hybrid_search(
        self,
        query_vector: List[float],
        sparse_vector: Dict[str, List],
        filters: FilterState,
        limit: int = 10,
    ) -> List[SearchResult]:
        """Hybrid search with RRF + soft filter-based reranking.

        - Numeric fields (e.g., price/rating) are hard filters in Qdrant.
        - Non-numeric EQ/IN filters are used as soft signals for reranking.
        """

        hard_filter, soft_conditions = self._build_filters(filters)

        # --- Dense search (default dense vector) ---
        dense_response = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=hard_filter,
            limit=limit * 2,
            with_payload=True,
            with_vectors=False,
        )
        dense_results = dense_response.points  # List[ScoredPoint]

        # --- Sparse search ("text_sparse" sparse vector) ---
        sparse_query = models.SparseVector(
            indices=sparse_vector["indices"],
            values=sparse_vector["values"],
        )
        sparse_response = await self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_query,
            using="text_sparse",
            query_filter=hard_filter,
            limit=limit * 2,
            with_payload=True,
            with_vectors=False,
        )
        sparse_results = sparse_response.points  # List[ScoredPoint]

        # --- RRF fusion (dense + sparse) ---
        fused: Dict[Any, float] = {}
        k_dense, k_sparse = 30, 60

        for rank, point in enumerate(dense_results):
            fused[point.id] = 1.0 / (rank + k_dense) * 2.0  # semantic boost

        for rank, point in enumerate(sparse_results):
            score = 1.0 / (rank + k_sparse)
            fused[point.id] = fused.get(point.id, 0.0) + score

        all_points = {p.id: p for p in dense_results + sparse_results}

        # --- Soft-filter-based reranking ---
        # For non-numeric filters, we give a bonus based on how many fields match.
        for point_id, point in all_points.items():
            payload = point.payload or {}
            soft_score = self._soft_match_score(payload, soft_conditions)
            if soft_score > 0:
                fused[point_id] += self.soft_match_weight * soft_score

        # --- Final sort & truncation ---
        sorted_results = sorted(fused.items(), key=lambda x: x[1], reverse=True)[
            :limit
        ]

        return [
            SearchResult(
                id=str(point_id),
                content=all_points[point_id].payload.get("content", ""),
                score=score,
                metadata=all_points[point_id].payload,
            )
            for point_id, score in sorted_results
        ]

    # -------------------------------------------------------------------------
    # FILTER BUILDING
    # -------------------------------------------------------------------------

    def _build_filters(
        self, filters: Optional[FilterState]
    ) -> Tuple[Optional[models.Filter], Dict[str, Any]]:
        """
        Split incoming filters into:
        - hard_filter: numeric / range filters -> Qdrant Filter
        - soft_conditions: non-numeric EQ/IN filters used only for reranking
        """
        if not filters or not getattr(filters, "conditions", None):
            return None, {}

        hard_conditions: List[models.FieldCondition] = []
        soft_conditions: Dict[str, Any] = {}

        for field, condition in filters.conditions.items():
            value = condition.value

            is_range_op = condition.op in {
                FilterOp.GT,
                FilterOp.GTE,
                FilterOp.LT,
                FilterOp.LTE,
            }
            is_numeric_field = field in self.numeric_filter_fields

            # Anything numeric-ish or range-based is HARD
            if is_range_op or is_numeric_field:
                field_condition = self._build_single_field_condition(field, condition)
                if field_condition is not None:
                    hard_conditions.append(field_condition)
            else:
                # Non-numeric EQ/IN → soft conditions for reranking
                if condition.op in {FilterOp.EQ, FilterOp.IN}:
                    soft_conditions[field] = condition
                else:
                    # Safety: if someone uses range on non-numeric, treat as hard
                    field_condition = self._build_single_field_condition(
                        field, condition
                    )
                    if field_condition is not None:
                        hard_conditions.append(field_condition)

        hard_filter = models.Filter(must=hard_conditions) if hard_conditions else None
        return hard_filter, soft_conditions

    def _build_single_field_condition(
        self, field: str, condition: Any
    ) -> Optional[models.FieldCondition]:
        """Convert a single FilterState condition to Qdrant FieldCondition."""
        value = condition.value

        if condition.op == FilterOp.EQ:
            # EQ -> MatchValue
            if isinstance(value, list):
                value = value[0] if value else None
            if value is None:
                return None
            return models.FieldCondition(
                key=field,
                match=models.MatchValue(value=value),
            )

        if condition.op == FilterOp.IN:
            # IN -> MatchAny
            match_values = value if isinstance(value, list) else [value]
            return models.FieldCondition(
                key=field,
                match=models.MatchAny(any=match_values),
            )

        # Range operators
        range_kwargs: Dict[str, float] = {}
        try:
            if condition.op == FilterOp.GT:
                range_kwargs["gt"] = float(value)
            elif condition.op == FilterOp.GTE:
                range_kwargs["gte"] = float(value)
            elif condition.op == FilterOp.LT:
                range_kwargs["lt"] = float(value)
            elif condition.op == FilterOp.LTE:
                range_kwargs["lte"] = float(value)
        except (TypeError, ValueError):
            # Not numeric, skip creating a range condition
            return None

        if not range_kwargs:
            return None

        return models.FieldCondition(
            key=field,
            range=models.Range(**range_kwargs),
        )

    # -------------------------------------------------------------------------
    # SOFT MATCH / RERANKING
    # -------------------------------------------------------------------------

    def _soft_match_score(
        self, payload: Dict[str, Any], soft_conditions: Dict[str, Any]
    ) -> float:
        """
        Compute how well this payload matches non-numeric filters.

        Simple heuristic:
        - +1 for each (field, value) EQ match
        - For IN, +#matches between payload values and condition values
        """
        if not soft_conditions:
            return 0.0

        score = 0.0

        for field, condition in soft_conditions.items():
            if field not in payload:
                continue

            payload_val = payload[field]
            cond_val = condition.value

            # Normalize everything to lowercase strings for robustness
            def to_list(v):
                if isinstance(v, list):
                    return v
                return [v]

            payload_values = [
                str(v).lower() for v in to_list(payload_val) if v is not None
            ]
            cond_values = [str(v).lower() for v in to_list(cond_val) if v is not None]

            if not payload_values or not cond_values:
                continue

            if condition.op == FilterOp.EQ:
                # EQ: any exact match is +1
                if any(v in cond_values for v in payload_values):
                    score += 1.0

            elif condition.op == FilterOp.IN:
                # IN: count how many condition values appear in payload
                matches = sum(1 for v in payload_values if v in cond_values)
                score += float(matches)

        return score

    # -------------------------------------------------------------------------
    # UPSERT
    # -------------------------------------------------------------------------

    async def upsert_product(
        self,
        id: str,
        vector: List[float],
        sparse: Dict[int, float],
        payload: Dict[str, Any],
    ):
        """Upsert product"""
        if isinstance(id, (int, float)):
            point_id = int(id)
        elif isinstance(id, str) and id.isdigit():
            point_id = int(id)
        else:
            point_id = str(id)

        await self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector={
                        "": vector,
                        "text_sparse": models.SparseVector(
                            indices=list(sparse.keys()),
                            values=list(sparse.values()),
                        ),
                    },
                    payload=payload,
                )
            ],
        )
