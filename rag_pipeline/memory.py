"""Conversation memory utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Turn:
    role: str
    text: str
    entity: Optional[str] = None


@dataclass
class CatState:
    turns: List[Turn] = field(default_factory=list)
    rolling_summary: Optional[str] = None
    last_entity: Optional[str] = None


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

    def last_k_text(self, cat: str, k: int) -> str:
        state = self.get(cat)
        return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns[-k:])

    def full_text(self, cat: str) -> str:
        state = self.get(cat)
        return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns)


__all__ = ["Turn", "CatState", "Memory"]
