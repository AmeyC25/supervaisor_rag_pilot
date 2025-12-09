import time
from typing import Dict, List
from .models import SearchRequest, SearchResult, FilterState
from .filter_extractor import FilterExtractor
from .vector_store import VectorStore
from .schema_retriever import SchemaRetriever
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
import asyncio

class RAGEngine:
    def __init__(self, enable_history: bool = False):
        print("Initializing RAGEngine (stateless mode)...")
        self.enable_history = False  # history disabled
        # Models
        self.dense_encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        self.sparse_encoder = SparseTextEmbedding("prithivida/Splade_PP_en_v1")
        
        # Core components
        self.vector_store = VectorStore()
        self.schema_retriever = SchemaRetriever(self.vector_store.client)
        self.filter_extractor = FilterExtractor(
            model="qwen3-beauty:latest",  # Use your model
            schema_retriever=self.schema_retriever
        )
        
        # Warmup
        self._warmup()
    
    def _warmup(self):
        print("Warming up models...")
        self.dense_encoder.encode("test", show_progress_bar=False)
        list(self.sparse_encoder.embed(["test"]))
    
    async def initialize(self):
        await self.vector_store.initialize()
    
    async def search(self, request: SearchRequest) -> List[SearchResult]:
        """Main search pipeline with optional conversation history"""
        start_time = time.perf_counter()
        
        # Stateless: no history or persisted filters
        # previous_filters = FilterState()
        # history: List[str] = []

        # Extract filters without history
        # new_conditions, filter_latency = await self.filter_extractor.extract_filters(
        #     query=request.query,
        #     # previous_filters=previous_filters,
        #     # conversation_history=history
        # )

        updated_filters = FilterState()
        # if new_conditions:
        #     updated_filters.update(new_conditions)

        # Generate embeddings
        dense_vector = self.dense_encoder.encode(request.query).tolist()
        sparse_result = list(self.sparse_encoder.embed([request.query]))[0]
        sparse_vector = {
            "indices": sparse_result.indices.tolist(),
            "values": sparse_result.values.tolist()
        }
        
        # Hybrid search
        results = await self.vector_store.hybrid_search(
            dense_vector,
            sparse_vector,
            updated_filters,
            limit=request.top_k
        )
        # print(f"h-rag results: {results} ")
        total_latency = (time.perf_counter() - start_time) * 1000
        
        print(f"Total: {total_latency:.1f}ms | Filters: {len(updated_filters.conditions)}")
        
        if total_latency > 700:
            print("⚠️ Warning: Latency target exceeded")
        
        return results
