from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)


class SessionResponse(BaseModel):
    session_id: str


class HealthResponse(BaseModel):
    status: str = "ok"


