from __future__ import annotations

import asyncio
import functools
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse

from rag_pipeline.pipeline import EnhancedPipeline
from telemetry.event_logger import event_logger

from ..core.lifecycle import RAG_EXECUTOR, state
from ..schemas import ChatRequest, HealthResponse, SessionResponse

router = APIRouter()


def _require_session(session_id: Optional[str]):
    if not session_id:
        raise HTTPException(status_code=401, detail="Missing X-Session-Id")


@router.get("/healthz", response_model=HealthResponse)
async def healthz():
    return HealthResponse()


@router.post("/sessions", response_model=SessionResponse)
async def create_session():
    assert state.session_store is not None
    session_id = await state.session_store.create()
    event_logger.log_session_start(session_id, {"endpoint": "rest"})
    return SessionResponse(session_id=session_id)


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    assert state.session_store is not None
    deleted = await state.session_store.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    event_logger.log_session_end(session_id, {"endpoint": "rest", "deleted": deleted})
    return JSONResponse({"deleted": True})


@router.post("/chat")
async def chat(req: ChatRequest, x_session_id: Optional[str] = Header(None)):
    """
    Non-streaming text endpoint for RAG chat.
    """
    assert state.session_store is not None
    _require_session(x_session_id)
    session = await state.session_store.get(x_session_id)  # type: ignore[arg-type]
    if not session:
        raise HTTPException(status_code=401, detail="Invalid session")

    event_logger.log_transcription(
        x_session_id,
        req.query,
        {"input_type": "rest_chat"},
    )

    try:
        rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]

        loop = asyncio.get_running_loop()
        rag_result = await loop.run_in_executor(
            RAG_EXECUTOR,
            functools.partial(rag_pipeline.handle, req.query, session_id=x_session_id),
        )
        speak_text = (rag_result.get("answer", "")).strip()
        canvas_spec_pipeline = rag_result.get("canvas_spec", "")

        combined_response = {
            "canvas_spec": canvas_spec_pipeline,
            "speak_text": speak_text,
            "rag_metadata": {
                "intent": rag_result.get("intent"),
                "category": rag_result.get("category"),
                "cached": rag_result.get("cached"),
                "tools_used": rag_result.get("tools_used"),
            },
        }
        event_logger.log_event(
            x_session_id,
            "api_response",
            "chat_response",
            payload={
                "input_query": req.query,
                "answer": speak_text,
                "metadata": combined_response["rag_metadata"],
            },
        )
        return JSONResponse(combined_response)
    except Exception as exc:  # pragma: no cover - runtime guard
        raise HTTPException(status_code=500, detail=str(exc))
