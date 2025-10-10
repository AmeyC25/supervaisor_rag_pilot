"""Test script to verify streaming functionality."""

import sys
import time
from rag_pipeline import EnhancedPipeline
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory
from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.config import MODEL_EMBED
from enhanced_knowledge_base import create_comprehensive_knowledge_base
import os


def test_streaming():
    """Test that streaming works correctly."""
    print("🧪 Testing streaming functionality...\n")
    
    # Initialize pipeline
    print("📦 Initializing pipeline...")
    index = EnhancedVectorIndex(MODEL_EMBED)
    product_docs = create_comprehensive_knowledge_base()
    index.add_product_docs(product_docs)
    index.build()
    
    cache = SemanticCache()
    memory = Memory()
    pipeline = EnhancedPipeline(index, cache, memory)
    print("✅ Pipeline initialized\n")
    
    # Test queries
    queries = [
        "Show me shampoos for dry hair",
        "which is cheapest?",
        "hello",
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n{'='*60}")
        print(f"🧪 Test {i}: {query}")
        print('='*60)
        
        # Track streaming
        tokens_received = []
        last_update = time.time()
        
        def stream_callback(token: str):
            """Print each token as it arrives."""
            nonlocal last_update
            tokens_received.append(token)
            current_time = time.time()
            delta = (current_time - last_update) * 1000
            print(f"[{len(tokens_received):3d}] +{delta:5.1f}ms: {repr(token)}")
            last_update = current_time
            sys.stdout.flush()
        
        print("\n📝 Streaming output:")
        start_time = time.time()
        
        try:
            result = pipeline.handle(query, stream_callback=stream_callback)
            
            elapsed = (time.time() - start_time) * 1000
            
            print(f"\n\n📊 Results:")
            print(f"   • Total tokens: {len(tokens_received)}")
            print(f"   • Total time: {elapsed:.1f}ms")
            print(f"   • Category: {result.get('category')}")
            print(f"   • Intent: {result.get('intent')}")
            print(f"   • Cached: {result.get('cached', False)}")
            print(f"   • Tools used: {result.get('tools_used', [])}")
            
            nlp_metrics = result.get('nlp_metrics', {})
            reuse_sim = nlp_metrics.get('reuse_similarity', 0.0)
            if reuse_sim > 0:
                print(f"   • Context reused: YES (similarity: {reuse_sim:.3f})")
            else:
                print(f"   • Context reused: NO")
            
            timings = result.get('timings_ms', {})
            e2e = timings.get('e2e_ms', 0)
            print(f"   • E2E latency: {e2e:.1f}ms")
            
            if len(tokens_received) > 0:
                print(f"\n✅ Streaming WORKING - received {len(tokens_received)} tokens")
            else:
                print(f"\n❌ Streaming NOT WORKING - received 0 tokens")
            
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n\n{'='*60}")
    print("🎉 Test complete!")
    print('='*60)


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        print("   Please run: export OPENAI_API_KEY='sk-...'")
        sys.exit(1)
    
    test_streaming()

