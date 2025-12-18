from __future__ import annotations
import asyncio
import uuid
import contextlib
from typing import Dict, Callable, Optional

# We no longer need the RAG pipeline components here
from rag_pipeline.pipeline import EnhancedPipeline
from telemetry.event_logger import event_logger
# from rag_pipeline.cache import SemanticCache
# from rag_pipeline.memory import Memory

# Import the new CanvasAgent
# from rag_pipeline.canvas_agent import CanvasAgent


class Session:
    """Holds state for a single user session."""

    def __init__(self, session_id: str, pipeline: EnhancedPipeline):
        """
        holds a EnhancedPipeline instance.
        """
        self.session_id = session_id
        self.pipeline = pipeline


class SessionStore:
    """Manages all active sessions."""

    def __init__(self, shared_pipeline_factory: Callable[[], EnhancedPipeline]):
        """
        Modified to accept a factory that produces EnhancedPipeline.
        """
        self._sessions: Dict[str, Session] = {}
        self._factory = shared_pipeline_factory
        self._lock = asyncio.Lock()

    async def create(self) -> str:
        """
        Creates a new session with a new EnhancedPipeline.
        """
        session_id = str(uuid.uuid4())
        welcome_text = "Hi I am Sam, your beauty voice assistant AI"
        
        # The factory now creates the EnhancedPipeline, which gets
        # its store_json from the AppState in main.py
        pipeline = self._factory()
        with contextlib.suppress(Exception):
            rag_pipeline = pipeline.get("rag_pipeline") if isinstance(pipeline, dict) else None
            if rag_pipeline and hasattr(rag_pipeline, "set_hybrid_session"):
                rag_pipeline.set_hybrid_session(session_id)  # type: ignore[attr-defined]
            if rag_pipeline and hasattr(rag_pipeline, "memory"):
                try:
                    category = rag_pipeline._category_for_memory(None)  # type: ignore[attr-defined]
                except Exception:
                    category = "general"
                rag_pipeline.memory.append_assistant(category, welcome_text)
                event_logger.log_event(
                    session_id,
                    "assistant",
                    "session_welcome",
                    payload={"text": welcome_text, "category": category},
                )

        session = Session(session_id, pipeline)
        async with self._lock:
            self._sessions[session_id] = session
        event_logger.log_session_start(session_id, {"source": "session_store"})
        return session_id

    async def get(self, session_id: str) -> Optional[Session]:
        """Gets an active session by ID."""
        async with self._lock:
            return self._sessions.get(session_id)

    async def delete(self, session_id: str) -> bool:
        """Deletes a session by ID."""
        async with self._lock:
            deleted = self._sessions.pop(session_id, None) is not None
        if deleted:
            event_logger.log_session_end(session_id, {"source": "session_store"})
        return deleted
