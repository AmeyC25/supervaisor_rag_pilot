from __future__ import annotations
import asyncio
import uuid
from typing import Dict, Callable, Optional

# We no longer need the RAG pipeline components here
from rag_pipeline.pipeline import EnhancedPipeline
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
        
        # The factory now creates the EnhancedPipeline, which gets
        # its store_json from the AppState in main.py
        pipeline = self._factory()
        
        session = Session(session_id, pipeline)
        async with self._lock:
            self._sessions[session_id] = session
        return session_id

    async def get(self, session_id: str) -> Optional[Session]:
        """Gets an active session by ID."""
        async with self._lock:
            return self._sessions.get(session_id)

    async def delete(self, session_id: str) -> bool:
        """Deletes a session by ID."""
        async with self._lock:
            return self._sessions.pop(session_id, None) is not None