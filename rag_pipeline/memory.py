# """Conversation memory utilities."""

# from __future__ import annotations

# import time
# from dataclasses import dataclass, field
# from typing import Any, Dict, List, Optional


# @dataclass
# class Turn:
#     role: str
#     text: str
#     entity: Optional[str] = None


# @dataclass
# class CachedToolContext:
#     query: str
#     query_embedding: List[float]
#     category: str
#     recommendations: List[Dict[str, Any]]
#     timestamp: float


# @dataclass
# class CatState:
#     turns: List[Turn] = field(default_factory=list)
#     rolling_summary: Optional[str] = None
#     last_entity: Optional[str] = None
#     last_entity_id: Optional[str] = None
#     last_docs: List[Any] = field(default_factory=list)
#     recent_tool_contexts: List[CachedToolContext] = field(default_factory=list)
#     preferences: Dict[str, str] = field(default_factory=dict)
#     last_product_info: Optional[Dict[str, Any]] = None
#     last_product_timestamp: float = 0.0
#     recent_products: List["ProductMemoryEntry"] = field(default_factory=list)
#     next_recommendation_offset: int = 0


# @dataclass
# class ProductMemoryEntry:
#     product: Dict[str, Any]
#     confidence: float
#     source: str
#     timestamp: float


# class Memory:
#     """Category-aware conversation memory with rolling summaries."""

#     def __init__(self):
#         self.by_cat: Dict[str, CatState] = {}
#         self.global_turn_counter = 0
#         self.last_used_category: Optional[str] = None
#         self.conversation_history: List[Dict[str, object]] = []

#     def get(self, cat: str) -> CatState:
#         return self.by_cat.setdefault(cat, CatState())

#     def append_user(self, cat: str, text: str, entity: Optional[str]):
#         state = self.get(cat)
#         state.turns.append(Turn("user", text, entity))
#         self.global_turn_counter += 1
#         self.last_used_category = cat

#         self.conversation_history.append({
#             "turn": self.global_turn_counter,
#             "role": "user",
#             "text": text,
#             "category": cat,
#             "entity": entity,
#             "timestamp": time.time(),
#         })

#     def append_assistant(self, cat: str, text: str):
#         state = self.get(cat)
#         state.turns.append(Turn("assistant", text))
#         self.global_turn_counter += 1
#         self.last_used_category = cat

#         self.conversation_history.append({
#             "turn": self.global_turn_counter,
#             "role": "assistant",
#             "text": text,
#             "category": cat,
#             "timestamp": time.time(),
#         })

#     def store_tool_context(
#         self,
#         cat: str,
#         query: str,
#         query_embedding: List[float],
#         recommendations: List[Dict[str, Any]],
#         max_entries: int = 3,
#     ) -> None:
#         state = self.get(cat)
#         context = CachedToolContext(
#             query=query,
#             query_embedding=query_embedding,
#             category=cat,
#             recommendations=recommendations,
#             timestamp=time.time(),
#         )
#         state.recent_tool_contexts.insert(0, context)
#         if len(state.recent_tool_contexts) > max_entries:
#             state.recent_tool_contexts = state.recent_tool_contexts[:max_entries]

#     def get_recent_tool_contexts(self, cat: str) -> List[CachedToolContext]:
#         return list(self.get(cat).recent_tool_contexts)

#     def get_all_recent_tool_contexts(self) -> List[CachedToolContext]:
#         contexts: List[CachedToolContext] = []
#         for state in self.by_cat.values():
#             contexts.extend(state.recent_tool_contexts)
#         return contexts

#     def get_latest_tool_context(self, cat: Optional[str]) -> Optional[CachedToolContext]:
#         if not cat:
#             return None
#         contexts = self.get(cat).recent_tool_contexts
#         return contexts[0] if contexts else None

#     def get_recent_categories(self, n: int = 3) -> List[str]:
#         if not self.conversation_history:
#             return []
#         recent_user_turns = [
#             turn for turn in self.conversation_history[-n * 2:] if turn["role"] == "user"
#         ][-n:]
#         return [turn["category"] for turn in recent_user_turns]

#     def get_last_user_category(self) -> Optional[str]:
#         for turn in reversed(self.conversation_history):
#             if turn["role"] == "user":
#                 return turn["category"]
#         return None

#     def set_preference(self, cat: str, topic: str, value: str) -> None:
#         state = self.get(cat)
#         state.preferences[topic] = value.strip()

#     def has_preference(self, cat: str, topic: str) -> bool:
#         state = self.get(cat)
#         return topic in state.preferences

#     def get_preferences(self, cat: str) -> Dict[str, str]:
#         state = self.get(cat)
#         return dict(state.preferences)

#     def clear_preferences(self, cat: str, topics: Optional[List[str]] = None) -> None:
#         state = self.get(cat)
#         if topics is None:
#             state.preferences.clear()
#             return
#         for topic in topics:
#             state.preferences.pop(topic, None)

#     def set_last_product(
#         self,
#         cat: str,
#         product: Dict[str, Any],
#         *,
#         confidence: float = 1.0,
#         source: str = "unknown",
#         max_entries: int = 5,
#     ) -> None:
#         state = self.get(cat)
#         entry = ProductMemoryEntry(
#             product=dict(product),
#             confidence=max(0.0, float(confidence)),
#             source=source,
#             timestamp=time.time(),
#         )
#         state.recent_products.insert(0, entry)

#         deduped: List[ProductMemoryEntry] = []
#         seen: set[str] = set()
#         for item in state.recent_products:
#             sku = str(
#                 item.product.get("sku")
#                 or item.product.get("SKU")
#                 or item.product.get("id")
#                 or item.product.get("product_id")
#                 or ""
#             )
#             key = sku or str(id(item.product))
#             if key in seen:
#                 continue
#             seen.add(key)
#             deduped.append(item)
#             if len(deduped) >= max_entries:
#                 break

#         state.recent_products = deduped
#         state.last_product_info = dict(entry.product)
#         state.last_product_timestamp = entry.timestamp

#     def get_last_product_entry(
#         self,
#         cat: Optional[str],
#         *,
#         min_confidence: float = 0.0,
#     ) -> Optional[ProductMemoryEntry]:
#         if not cat:
#             return None
#         state = self.get(cat)
#         if not state.recent_products:
#             return None
#         for entry in state.recent_products:
#             if entry.confidence >= min_confidence:
#                 return entry
#         # return most recent even if below threshold
#         return state.recent_products[0]

#     def get_last_product(self, cat: Optional[str], *, min_confidence: float = 0.0) -> Optional[Dict[str, Any]]:
#         if not cat:
#             return None
#         entry = self.get_last_product_entry(cat, min_confidence=min_confidence)
#         if not entry:
#             return None
#         return dict(entry.product)

#     def get_recommendation_offset(self, cat: Optional[str]) -> int:
#         if not cat:
#             return 0
#         return self.get(cat).next_recommendation_offset

#     def set_recommendation_offset(self, cat: Optional[str], offset: int) -> None:
#         if not cat:
#             return
#         self.get(cat).next_recommendation_offset = max(0, int(offset))

#     def get_seen_skus(self, cat: Optional[str], limit: int = 12) -> List[str]:
#         if not cat:
#             return []
#         state = self.get(cat)
#         seen: List[str] = []
#         for entry in state.recent_products:
#             sku = (
#                 entry.product.get("sku")
#                 or entry.product.get("SKU")
#                 or entry.product.get("product_id")
#                 or entry.product.get("id")
#             )
#             if not sku:
#                 continue
#             sku_str = str(sku).strip().lower()
#             if sku_str and sku_str not in seen:
#                 seen.append(sku_str)
#             if len(seen) >= limit:
#                 break
#         return seen

#     def last_k_text(self, cat: str, k: int) -> str:
#         state = self.get(cat)
#         return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns[-k:])

#     def full_text(self, cat: str) -> str:
#         state = self.get(cat)
#         return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns)


# __all__ = ["Turn", "CatState", "ProductMemoryEntry", "Memory"]



"""Conversation memory utilities."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import SUMMARY_BUFFER_TURNS

logger = logging.getLogger(__name__)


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
    rolling_summary: Optional[str] = None  # kept for future use but not used by new algo
    last_entity: Optional[str] = None
    last_entity_id: Optional[str] = None
    last_docs: List[Any] = field(default_factory=list)
    recent_tool_contexts: List[CachedToolContext] = field(default_factory=list)
    preferences: Dict[str, str] = field(default_factory=dict)
    last_product_info: Optional[Dict[str, Any]] = None
    last_product_timestamp: float = 0.0
    recent_products: List["ProductMemoryEntry"] = field(default_factory=list)
    next_recommendation_offset: int = 0


@dataclass
class ProductMemoryEntry:
    product: Dict[str, Any]
    confidence: float
    source: str
    timestamp: float


class Memory:
    """
    Category-aware conversation memory + GLOBAL rolling summary.

    Global summary algo (conversation-only, no category splits):

    - Maintain a buffer of raw conversation turns (user/assistant) that have
      NOT yet been summarized.
    - When buffer length reaches 16:
        1. Build a new summary from:
            - previous global summary (if any)
            - these 16 turns
        2. Store it as the updated global summary.
        3. Reset the buffer to ONLY the trailing bridge turns from this window
           (default configured to 3).
    - Then buffer grows again from that bridge: 4, 5, ... up to 16; summarize
      using (previous summary + these 16), and keep only the trailing bridge turns.
    """

    def __init__(self):
        self.by_cat: Dict[str, CatState] = {}
        self.global_turn_counter = 0
        self.last_used_category: Optional[str] = None
        self.conversation_history: List[Dict[str, object]] = []

        # ---------- GLOBAL SUMMARY STATE ----------
        # Running compressed view of the whole conversation
        self._summary_text: Optional[str] = None
        # Unsummarized raw turns since the last summary reset (plus bridge)
        self._summary_buffer: List[Dict[str, Any]] = []
        # 16-window size and trailing bridge turns (configurable)
        self._summary_window_size: int = 16
        self._summary_trailing_turns: int = SUMMARY_BUFFER_TURNS
        # -----------------------------------------

    def get(self, cat: str) -> CatState:
        return self.by_cat.setdefault(cat, CatState())



# ---------- NEW: buffer getter ----------
    def get_summary_buffer(self) -> List[Dict[str, Any]]:
        """
        Return a copy of the unsummarized tail buffer used by the 16-turn algo.

        Before the first summary:
            buffer == full conversation (user+assistant turns).
        After each summary:
            buffer == last N bridge turns (configured via SUMMARY_BUFFER_TURNS)
            from that window + any newer turns.
        """
        return list(self._summary_buffer)
    # ------------------------------------------------------------------
    # GLOBAL SUMMARY SUPPORT
    # ------------------------------------------------------------------
    def _on_new_turn_for_summary(self, turn: Dict[str, Any]) -> None:
        """
        Track conversation turns to drive the 16-window global summary algo.

        We only care about user/assistant textual turns; no tool or system roles.
        """
        try:
            role = str(turn.get("role") or "").lower()
            if role not in {"user", "assistant"}:
                return
            self._summary_buffer.append(turn)
            if len(self._summary_buffer) >= self._summary_window_size:
                self._summarize_buffer()
        except Exception as exc:
            logger.warning("Error updating summary buffer: %s", exc)

    def _summarize_buffer(self) -> None:
        """
        Summarize the current buffer of turns + previous summary into
        an updated global summary, then reset buffer to the trailing bridge turns.
        """
        if not self._summary_buffer:
            return

        # Build text for the 16-turn window
        window_lines: List[str] = []
        for t in self._summary_buffer:
            role = str(t.get("role") or "")
            text = str(t.get("text") or "").strip()
            if not text:
                continue
            window_lines.append(f"{role}: {text}")

        if not window_lines:
            return

        prev_summary = (self._summary_text or "").strip()

        system = (
            "You are a system that maintains a concise running summary of a chat "
            "between a user and a shopping assistant.\n"
            "- Keep only important user goals, preferences, constraints, and decisions.\n"
            # "- Note any unresolved questions or next steps.\n"
            "- Ignore small-talk and filler.\n"
            "- The summary should be short, factual, and suitable as context for future turns."
            "- Make it in past tense so it is usable along with recent turns.\n"
        )

        parts: List[str] = []
        if prev_summary:
            parts.append("Existing summary of the conversation so far:")
            parts.append(prev_summary)
        parts.append("New conversation turns:")
        parts.append("\n".join(window_lines))
        parts.append(
            "Write an UPDATED concise summary that captures both the existing summary and these new turns. "
            "Return only the summary text."
        )
        prompt = "\n\n".join(parts)

        try:
            # Lazy import to avoid any chance of circular imports at module load time
            from .llm import llm_generate
            from .config import MODEL_RESPONSE, MODEL_RESPONSE_BASE_URL

            summary, _, _ = llm_generate(
                MODEL_RESPONSE,
                system,
                prompt,
                max_tokens=256,
                is_main_llm=False,
                model_base_url=MODEL_RESPONSE_BASE_URL,
                stream_callback=None,
                request_id=None,
            )
            new_summary = (summary or "").strip()
            if not new_summary:
                return

            # Update global summary
            self._summary_text = new_summary

            # Keep only the configured bridge turns for the next window
            trailing = max(0, min(self._summary_trailing_turns, len(self._summary_buffer)))
            if trailing:
                self._summary_buffer = self._summary_buffer[-trailing:]
            else:
                self._summary_buffer = []

        except Exception as exc:
            logger.warning("Conversation summarization failed: %s", exc)

    def get_conversation_summary(self) -> Optional[str]:
        """Return the global rolling summary (may be None if not enough turns yet)."""
        return self._summary_text

    # ------------------------------------------------------------------
    # CORE MEMORY API
    # ------------------------------------------------------------------
    def append_user(self, cat: str, text: str, entity: Optional[str]):
        state = self.get(cat)
        state.turns.append(Turn("user", text, entity))
        self.global_turn_counter += 1
        self.last_used_category = cat

        entry: Dict[str, Any] = {
            "turn": self.global_turn_counter,
            "role": "user",
            "text": text,
            "category": cat,
            "entity": entity,
            "timestamp": time.time(),
        }
        self.conversation_history.append(entry)
        # Feed into global summary pipeline (conversation-only)
        self._on_new_turn_for_summary(entry)

    def append_assistant(self, cat: str, text: str):
        state = self.get(cat)
        state.turns.append(Turn("assistant", text))
        self.global_turn_counter += 1
        self.last_used_category = cat

        entry: Dict[str, Any] = {
            "turn": self.global_turn_counter,
            "role": "assistant",
            "text": text,
            "category": cat,
            "timestamp": time.time(),
        }
        self.conversation_history.append(entry)
        # Feed into global summary pipeline
        self._on_new_turn_for_summary(entry)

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

    def get_all_recent_tool_contexts_sorted(self) -> List[CachedToolContext]:
        """
        Return all cached tool contexts sorted by most recent timestamp first.
        Helps the router prioritize the latest visible products regardless of category.
        """
        all_ctx = self.get_all_recent_tool_contexts()
        try:
            return sorted(all_ctx, key=lambda c: getattr(c, "timestamp", 0.0), reverse=True)
        except Exception:
            return all_ctx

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

    def set_last_product(
        self,
        cat: str,
        product: Dict[str, Any],
        *,
        confidence: float = 1.0,
        source: str = "unknown",
        max_entries: int = 5,
    ) -> None:
        state = self.get(cat)
        entry = ProductMemoryEntry(
            product=dict(product),
            confidence=max(0.0, float(confidence)),
            source=source,
            timestamp=time.time(),
        )
        state.recent_products.insert(0, entry)

        deduped: List[ProductMemoryEntry] = []
        seen: set[str] = set()
        for item in state.recent_products:
            sku = str(
                item.product.get("sku")
                or item.product.get("SKU")
                or item.product.get("id")
                or item.product.get("product_id")
                or ""
            )
            key = sku or str(id(item.product))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= max_entries:
                break

        state.recent_products = deduped
        state.last_product_info = dict(entry.product)
        state.last_product_timestamp = entry.timestamp

    def get_last_product_entry(
        self,
        cat: Optional[str],
        *,
        min_confidence: float = 0.0,
    ) -> Optional[ProductMemoryEntry]:
        if not cat:
            return None
        state = self.get(cat)
        if not state.recent_products:
            return None
        for entry in state.recent_products:
            if entry.confidence >= min_confidence:
                return entry
        # return most recent even if below threshold
        return state.recent_products[0]

    def get_last_product(self, cat: Optional[str], *, min_confidence: float = 0.0) -> Optional[Dict[str, Any]]:
        if not cat:
            return None
        entry = self.get_last_product_entry(cat, min_confidence=min_confidence)
        if not entry:
            return None
        return dict(entry.product)

    def get_recommendation_offset(self, cat: Optional[str]) -> int:
        if not cat:
            return 0
        return self.get(cat).next_recommendation_offset

    def set_recommendation_offset(self, cat: Optional[str], offset: int) -> None:
        if not cat:
            return
        self.get(cat).next_recommendation_offset = max(0, int(offset))

    def get_seen_skus(self, cat: Optional[str], limit: int = 12) -> List[str]:
        if not cat:
            return []
        state = self.get(cat)
        seen: List[str] = []
        for entry in state.recent_products:
            sku = (
                entry.product.get("sku")
                or entry.product.get("SKU")
                or entry.product.get("product_id")
                or entry.product.get("id")
            )
            if not sku:
                continue
            sku_str = str(sku).strip().lower()
            if sku_str and sku_str not in seen:
                seen.append(sku_str)
            if len(seen) >= limit:
                break
        return seen

    def last_k_text(self, cat: str, k: int) -> str:
        state = self.get(cat)
        return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns[-k:])

    def full_text(self, cat: str) -> str:
        state = self.get(cat)
        return "\n".join(f"{turn.role}: {turn.text}" for turn in state.turns)


__all__ = ["Turn", "CatState", "ProductMemoryEntry", "Memory"]
