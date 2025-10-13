from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Dict, Optional

from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory
from rag_pipeline.pipeline import EnhancedPipeline


@dataclass
class SessionState:
    cache: SemanticCache
    memory: Memory
    pipeline: EnhancedPipeline
    last_used_ts: float


class SessionStore:
    def __init__(self, shared_pipeline_factory):
        # shared_pipeline_factory(index) -> EnhancedPipeline with per-session cache/memory injected later
        self._sessions: Dict[str, SessionState] = {}
        self._lock = asyncio.Lock()
        self._shared_pipeline_factory = shared_pipeline_factory

    async def create(self) -> str:
        async with self._lock:
            session_id = str(uuid.uuid4())
            cache = SemanticCache()
            memory = Memory()
            # Build pipeline using shared index from factory, but override cache/memory
            pipeline = self._shared_pipeline_factory(cache=cache, memory=memory)
            self._sessions[session_id] = SessionState(
                cache=cache,
                memory=memory,
                pipeline=pipeline,
                last_used_ts=time.time(),
            )
            return session_id

    async def get(self, session_id: str) -> Optional[SessionState]:
        state = self._sessions.get(session_id)
        if state:
            state.last_used_ts = time.time()
        return state

    async def delete(self, session_id: str) -> bool:
        async with self._lock:
            return self._sessions.pop(session_id, None) is not None

    async def touch(self, session_id: str) -> None:
        state = self._sessions.get(session_id)
        if state:
            state.last_used_ts = time.time()

    async def evict_idle(self, max_idle_seconds: int) -> int:
        now = time.time()
        to_delete = []
        async with self._lock:
            for sid, state in self._sessions.items():
                if now - state.last_used_ts > max_idle_seconds:
                    to_delete.append(sid)
            for sid in to_delete:
                self._sessions.pop(sid, None)
        return len(to_delete)


