"""Conversation memory utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Turn:
    role: str
    text: str
    entity: Optional[str] = None


@dataclass
class CachedToolContext:
    query: str
    query_embedding: List[float]
    category: str
    recommendations: List[Dict[str, Any]]
    timestamp: float


@dataclass
class CatState:
    turns: List[Turn] = field(default_factory=list)
    rolling_summary: Optional[str] = None
    last_entity: Optional[str] = None
    last_entity_id: Optional[str] = None
    last_docs: List[Any] = field(default_factory=list)
    recent_tool_contexts: List[CachedToolContext] = field(default_factory=list)
    preferences: Dict[str, str] = field(default_factory=dict)


class Memory:
    """Category-aware conversation memory with rolling summaries."""

    def __init__(self):
        self.by_cat: Dict[str, CatState] = {}
        self.global_turn_counter = 0
        self.last_used_category: Optional[str] = None
        self.conversation_history: List[Dict[str, object]] = []

    def get(self, cat: str) -> CatState:
        return self.by_cat.setdefault(cat, CatState())

    def append_user(self, cat: str, text: str, entity: Optional[str]):
        state = self.get(cat)
        state.turns.append(Turn("user", text, entity))
        self.global_turn_counter += 1
        self.last_used_category = cat

        self.conversation_history.append({
            "turn": self.global_turn_counter,
            "role": "user",
            "text": text,
            "category": cat,
            "entity": entity,
            "timestamp": time.time(),
        })

    def append_assistant(self, cat: str, text: str):
        state = self.get(cat)
        state.turns.append(Turn("assistant", text))
        self.global_turn_counter += 1
        self.last_used_category = cat

        self.conversation_history.append({
            "turn": self.global_turn_counter,
            "role": "assistant",
            "text": text,
            "category": cat,
            "timestamp": time.time(),
        })

    def store_tool_context(
        self,
        cat: str,
        query: str,
        query_embedding: List[float],
        recommendations: List[Dict[str, Any]],
        max_entries: int = 3,
    ) -> None:
        state = self.get(cat)
        context = CachedToolContext(
            query=query,
            query_embedding=query_embedding,
            category=cat,
            recommendations=recommendations,
            timestamp=time.time(),
        )
        state.recent_tool_contexts.insert(0, context)
        if len(state.recent_tool_contexts) > max_entries:
            state.recent_tool_contexts = state.recent_tool_contexts[:max_entries]

    def get_recent_tool_contexts(self, cat: str) -> List[CachedToolContext]:
        return list(self.get(cat).recent_tool_contexts)

    def get_all_recent_tool_contexts(self) -> List[CachedToolContext]:
        contexts: List[CachedToolContext] = []
        for state in self.by_cat.values():
            contexts.extend(state.recent_tool_contexts)
        return contexts

    def get_latest_tool_context(self, cat: Optional[str]) -> Optional[CachedToolContext]:
        if not cat:
            return None
        contexts = self.get(cat).recent_tool_contexts
        return contexts[0] if contexts else None

    def get_recent_categories(self, n: int = 3) -> List[str]:
        if not self.conversation_history:
            return []
        recent_user_turns = [
            turn for turn in self.conversation_history[-n * 2:] if turn["role"] == "user"
        ][-n:]
        return [turn["category"] for turn in recent_user_turns]

    def get_last_user_category(self) -> Optional[str]:
        for turn in reversed(self.conversation_history):
            if turn["role"] == "user":
                return turn["category"]
        return None

    def set_preference(self, cat: str, topic: str, value: str) -> None:
        state = self.get(cat)
        state.preferences[topic] = value.strip()

    def has_preference(self, cat: str, topic: str) -> bool:
        state = self.get(cat)
        return topic in state.preferences

    def get_preferences(self, cat: str) -> Dict[str, str]:
        state = self.get(cat)
        return dict(state.preferences)

    def clear_preferences(self, cat: str, topics: Optional[List[str]] = None) -> None:
        state = self.get(cat)
        if topics is None:
            state.preferences.clear()
            return
        for topic in topics:
            state.preferences.pop(topic, None)

    def last_k_text(self, cat: str, k: int) -> str:
        state = self.get(cat)
        return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns[-k:])

    def full_text(self, cat: str) -> str:
        state = self.get(cat)
        return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns)


__all__ = ["Turn", "CatState", "Memory"]
