import os
from qdrant_client import AsyncQdrantClient, models
from typing import List, Dict, Any
import numpy as np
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
    
    async def initialize(self):
        try:
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.embedding_dim,
                    distance=models.Distance.COSINE
                ),
                sparse_vectors_config={
                    "text_sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams()
                    )
                }
            )
        except Exception as e:
            print(f"Collection exists: {e}")
    
    async def hybrid_search(
        self,
        query_vector: List[float],
        sparse_vector: Dict[str, List],
        filters: FilterState,
        limit: int = 10
    ) -> List[SearchResult]:
        """Simple hybrid search with RRF fusion"""
        
        qdrant_filter = self._build_qdrant_filter(filters)
        
        # Dense search
        dense_results = await self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=qdrant_filter,
            limit=limit * 2,
            with_payload=True,
            with_vectors=False
        )
        
        # Sparse search
        sparse_results = await self.client.search(
            collection_name=self.collection_name,
            query_vector=models.NamedSparseVector(
                name="text_sparse",
                vector=models.SparseVector(
                    indices=sparse_vector["indices"],
                    values=sparse_vector["values"]
                )
            ),
            query_filter=qdrant_filter,
            limit=limit * 2,
            with_payload=True,
            with_vectors=False
        )
        
        # RRF fusion
        fused = {}
        k_dense, k_sparse = 30, 60
        
        for rank, point in enumerate(dense_results):
            fused[point.id] = 1.0 / (rank + k_dense) * 2.0  # Boost semantic
        
        for rank, point in enumerate(sparse_results):
            score = 1.0 / (rank + k_sparse)
            fused[point.id] = fused.get(point.id, 0) + score
        
        # Return sorted
        all_points = {p.id: p for p in dense_results + sparse_results}
        sorted_results = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:limit]
        
        return [
            SearchResult(
                id=str(point_id),
                content=all_points[point_id].payload.get("content", ""),
                score=score,
                metadata=all_points[point_id].payload
            )
            for point_id, score in sorted_results
        ]
    
    def _build_qdrant_filter(self, filters: FilterState) -> models.Filter:
        """Convert FilterState to Qdrant filter"""
        if not filters.conditions:
            return None
        
        conditions = []
        for field, condition in filters.conditions.items():
            # Handle array values
            value = condition.value
            
            if condition.op == FilterOp.EQ:
                if isinstance(value, list):
                    value = value[0] if value else ""
                conditions.append(
                    models.FieldCondition(
                        key=field,
                        match=models.MatchValue(value=value)
                    )
                )
            elif condition.op == FilterOp.IN:
                match_values = value if isinstance(value, list) else [value]
                conditions.append(
                    models.FieldCondition(
                        key=field,
                        match=models.MatchAny(any=match_values)
                    )
                )
            else:  # Range operators
                range_kwargs = {}
                if condition.op == FilterOp.GT:
                    range_kwargs["gt"] = float(value)
                elif condition.op == FilterOp.GTE:
                    range_kwargs["gte"] = float(value)
                elif condition.op == FilterOp.LT:
                    range_kwargs["lt"] = float(value)
                elif condition.op == FilterOp.LTE:
                    range_kwargs["lte"] = float(value)
                
                conditions.append(
                    models.FieldCondition(
                        key=field,
                        range=models.Range(**range_kwargs)
                    )
                )
        
        return models.Filter(must=conditions) if conditions else None
    
    async def upsert_product(
        self,
        id: str,
        vector: List[float],
        sparse: Dict[int, float],
        payload: Dict[str, Any]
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
            points=[models.PointStruct(
                id=point_id,
                vector={
                    "": vector,
                    "text_sparse": models.SparseVector(
                        indices=list(sparse.keys()),
                        values=list(sparse.values())
                    )
                },
                payload=payload
            )]
        )
