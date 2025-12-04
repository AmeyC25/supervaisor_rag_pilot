import aiohttp
import asyncio
from datetime import datetime

class RAGClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.conversation_id = f"test_{datetime.now().timestamp():.0f}"
    
    async def search(self, query: str, verbose: bool = True):
        payload = {
            "query": query,
            "conversation_id": self.conversation_id,
            "top_k": 5
        }
        
        start_time = asyncio.get_event_loop().time()
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/search",
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                
                latency = (asyncio.get_event_loop().time() - start_time) * 1000
                
                if response.status != 200:
                    print(f"❌ Error {response.status}: {await response.text()}")
                    return
                
                results = await response.json()
                
                print(f"\n{'='*60}")
                print(f"Query: '{query}'")
                print(f"Latency: {latency:.1f}ms | Conversation: {self.conversation_id[:8]}...")
                print(f"{'='*60}")
                
                if not results:
                    print("⚠️  No results found")
                    return
                
                print(f"📊 Found {len(results)} results:\n")
                
                for idx, result in enumerate(results, 1):
                    print(f"{idx}. {result['content']}")
                    print(f"   ID: {result['id']} | Score: {result['score']:.3f}")
                    print(f"   Price: ${result['metadata']['price']} | Category: {result['metadata']['category']}")
                    if "brand" in result['metadata']:
                        print(f"   Brand: {result['metadata']['brand']}")
                    if "rating" in result['metadata']:
                        print(f"   Rating: ⭐ {result['metadata']['rating']}")
                    print()
                
                return results

async def run_test_scenario():
    """Test grounded filter system"""
    client = RAGClient()
    
    print("🚀 Testing Grounded Filter Extraction")
    print("This demo shows hallucination prevention and schema validation")
    
    # Test hallucination prevention
    await client.search("Show me Nike beauty products")  # Should return [] (brand not in DB)
    await client.search("Fragrances under $50")          # Should return discounted scents
    await client.search("Clear filters")                 # Should return all
    await client.search("Curl defining haircare")        # Should narrow to curl care

async def interactive_mode():
    """Interactive chat mode"""
    client = RAGClient()
    print("\n💬 Interactive Mode (type 'quit' to exit)")
    
    while True:
        query = input("\nEnter query: ").strip()
        if query.lower() in ['quit', 'exit', 'q']:
            break
        if not query:
            continue
        
        await client.search(query)

if __name__ == "__main__":
    import sys
    
    # Check server health
    async def check_health():
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get("http://localhost:8000/health") as resp:
                    return resp.status == 200
        except:
            return False
    
    if not asyncio.run(check_health()):
        print("❌ Server not running! Start it first:")
        print("   python main.py")
        sys.exit(1)
    
    # asyncio.run(run_test_scenario())
    asyncio.run(interactive_mode())
