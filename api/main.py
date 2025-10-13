from __future__ import annotations

import asyncio
import os
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.config import MODEL_EMBED
from rag_pipeline.knowledge import load_product_docs_from_json
from enhanced_knowledge_base import create_comprehensive_knowledge_base
from rag_pipeline.pipeline import EnhancedPipeline
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory

from .schemas import ChatRequest, SessionResponse, HealthResponse
from .session_manager import SessionStore


app = FastAPI(title="RAG Pipeline API", version="1.0.0")

# Optional CORS - adjust as needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    shared_index: Optional[EnhancedVectorIndex] = None
    session_store: Optional[SessionStore] = None


state = AppState()


def build_shared_index() -> EnhancedVectorIndex:
    index = EnhancedVectorIndex(MODEL_EMBED)
    # Prefer project root product.json
    root_dir = os.path.dirname(os.path.dirname(__file__))
    product_json_path = os.path.join(root_dir, "product.json")
    if os.path.exists(product_json_path):
        product_docs = load_product_docs_from_json(product_json_path)
    else:
        product_docs = create_comprehensive_knowledge_base()
    index.add_product_docs(product_docs)
    index.build()
    return index


def pipeline_factory(*, cache: SemanticCache, memory: Memory) -> EnhancedPipeline:
    assert state.shared_index is not None, "Shared index not initialized"
    return EnhancedPipeline(state.shared_index, cache, memory)


@app.on_event("startup")
async def on_startup():
    state.shared_index = build_shared_index()
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)


@app.get("/healthz", response_model=HealthResponse)
async def healthz():
    return HealthResponse()


@app.post("/sessions", response_model=SessionResponse)
async def create_session():
    assert state.session_store is not None
    session_id = await state.session_store.create()
    return SessionResponse(session_id=session_id)


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    assert state.session_store is not None
    deleted = await state.session_store.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return JSONResponse({"deleted": True})


def _require_session(session_id: Optional[str]):
    if not session_id:
        raise HTTPException(status_code=401, detail="Missing X-Session-Id")


@app.post("/chat")
async def chat(req: ChatRequest, x_session_id: Optional[str] = Header(None)):
    assert state.session_store is not None
    _require_session(x_session_id)
    session = await state.session_store.get(x_session_id)  # type: ignore[arg-type]
    if not session:
        raise HTTPException(status_code=401, detail="Invalid session")
    try:
        result = session.pipeline.handle(req.query)
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    # Accept early to read headers/query
    await websocket.accept()
    try:
        session_id = websocket.headers.get("X-Session-Id") or websocket.query_params.get("session_id")
        if not session_id:
            await websocket.close(code=1008)  # Policy violation
            return

        assert state.session_store is not None
        session = await state.session_store.get(session_id)
        if not session:
            await websocket.close(code=1008)
            return

        queue: asyncio.Queue[str] = asyncio.Queue()
        tokens_sent = {"n": 0}

        def stream_callback(token: str):
            # Thread-safe enqueue into asyncio loop
            try:
                loop.call_soon_threadsafe(queue.put_nowait, token)
                # Track that we streamed something
                def _inc():
                    tokens_sent["n"] += 1
                loop.call_soon_threadsafe(_inc)
            except Exception:
                pass

        loop = asyncio.get_event_loop()

        async def producer():
            # Run blocking pipeline in a thread, streaming tokens via queue
            await loop.run_in_executor(None, session.pipeline.handle, """""",)  # placeholder to bind signature

        # Actually run pipeline with real query by receiving first message from client (optional)
        # For raw token stream, we don't expect incoming messages; use ?q= in query if desired
        query = websocket.query_params.get("q")
        if not query:
            # If client sends a message as first frame, treat as query
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.05)
                query = msg
            except Exception:
                query = ""
        if not query:
            await websocket.close(code=1008)
            return

        # Start pipeline in executor
        def run_pipeline():
            result = session.pipeline.handle(query, stream_callback=stream_callback)
            # If no tokens streamed (e.g., cache hit), send final answer
            if tokens_sent["n"] == 0:
                final_stream = result.get("answer_stream") or [result.get("answer", "")]
                for part in final_stream:
                    try:
                        loop.call_soon_threadsafe(queue.put_nowait, str(part))
                    except Exception:
                        break

        task = loop.run_in_executor(None, run_pipeline)

        # Forward tokens to client until executor finishes
        while True:
            # Send tokens as they arrive; exit when worker is done and queue drained
            if task.done() and queue.empty():
                break
            try:
                token = await asyncio.wait_for(queue.get(), timeout=0.05)
                await websocket.send_text(token)
            except asyncio.TimeoutError:
                pass

        await websocket.close(code=1000)

    except WebSocketDisconnect:
        # Client disconnected; nothing to do
        return
    except Exception:
        try:
            await websocket.close(code=1011)
        except Exception:
            pass


