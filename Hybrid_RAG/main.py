from fastapi import FastAPI, HTTPException
from .rag_engine import RAGEngine
from .models import SearchRequest, SearchResult
import asyncio

app = FastAPI(title="Grounded Hybrid RAG API")
rag_engine = None

@app.on_event("startup")
async def startup_event():
    global rag_engine
    rag_engine = RAGEngine()
    await rag_engine.initialize()
    print("✅ Grounded RAG system ready")

@app.post("/search", response_model=list[SearchResult])
async def search(request: SearchRequest):
    try:
        results = await rag_engine.search(request)
        return results
    except Exception as e:
        print(f"❌ Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "grounded": True, "latency_target": "<700ms"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)