from __future__ import annotations
from rag_pipeline.index import EnhancedVectorIndex
from typing import Optional, List, Dict, Any, TypedDict # NEW: Added TypedDict
from .session_manager import SessionStore

from pydantic import BaseModel, Field

StoreJSON = Dict[str, Any]

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)


class SessionResponse(BaseModel):
    session_id: str


class HealthResponse(BaseModel):
    status: str = "ok"


class AppState:
    # NEW: We store the shared RAG index globally
    shared_index: Optional[EnhancedVectorIndex] = None
    # We store the store's JSON data globally
    store_json: Optional[StoreJSON] = None
    session_store: Optional[SessionStore] = None


