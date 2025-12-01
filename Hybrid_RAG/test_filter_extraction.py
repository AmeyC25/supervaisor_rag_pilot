import asyncio
from filter_extractor import FilterExtractor
from .models import FilterState
from .vector_store import VectorStore
from .schema_retriever import SchemaRetriever
async def test():
    schema_retriever = SchemaRetriever(VectorStore().client)
    extractor = FilterExtractor(model="llama-3.2-filtered", schema_retriever=schema_retriever)
    
    # Test cases
    test_cases = [
        "Show me fragrances under $50",
        "Now show me haircare above that price", 
        "Filter by skincare category",
        "No filters here, just search"
    ]
    
    for query in test_cases:
        print(f"\n{'='*50}")
        print(f"Testing: '{query}'")
        print('='*50)
        
        previous_filters = FilterState()
        conditions, latency = await extractor.extract_filters(query, previous_filters, timeout=2.0)
        
        print(f"✅ Success: {len(conditions)} filters extracted in {latency:.1f}ms")
        for c in conditions:
            print(f"   - {c.field} {c.op} {c.value}")

if __name__ == "__main__":
    # Start Ollama first!
    print("Make sure Ollama is running: ollama serve")
    asyncio.run(test())
