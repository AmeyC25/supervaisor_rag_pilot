


# class SentenceChunker:
#     """
#     Accumulates text and yields chunks of exactly 3 sentences (strictly split on '.').
#     - A sentence ends at '.'.
#     - As soon as 3 non-empty sentences are available, emit one chunk.
#     - Emitted chunk has ALL '.' removed.
#     - Trailing content with <3 sentences is retained and NOT sent.
#     """
#     __slots__ = ("_buf", "_accum")

#     def __init__(self) -> None:
#         self._buf: str = ""
#         self._accum: list[str] = []

#     def feed(self, text: str) -> list[str]:
#         """
#         Add text; return 0..N chunks, each containing 3 sentences (periods removed).
#         """
#         if not text:
#             return []
#         self._buf += text
#         out: list[str] = []

#         # Extract sentences strictly by '.' and collect non-empty ones.
#         while True:
#             idx = self._buf.find(".")
#             if idx == -1:
#                 break

#             # Extract sentence BEFORE the '.'; advance buffer past the '.'
#             raw = self._buf[:idx]
#             self._buf = self._buf[idx + 1 :]

#             # Normalize whitespace; skip empty sentences
#             sent = " ".join(raw.split()).strip()
#             if sent:
#                 self._accum.append(sent)

#             # Emit chunks as long as we have 3 sentences accumulated
#             while len(self._accum) >= 2:
#                 chunk = " ".join(self._accum[:2])
#                 del self._accum[:2]
#                 # Strict requirement: remove full stops from the text being sent
#                 chunk = chunk.replace(".", "")
#                 out.append(chunk)

#         return out

#     def flush_unterminated(self) -> str:
#         """
#         Return remaining unterminated content (NOT for audio) and clear internal state.
#         """
#         rem_parts: list[str] = []
#         if self._accum:
#             rem_parts.append(" ".join(self._accum))
#         if self._buf:
#             rem_parts.append(self._buf)
#         rem = " ".join(" ".join(rem_parts).split()).strip()
#         self._accum.clear()
#         self._buf = ""
#         return rem


# class SentenceChunker:
#     """
#     Accumulates text and yields chunks of exactly K sentences (strictly split on '.').
#     - A sentence ends at '.' (every '.' is a terminator; ellipses '...' will yield empties that are ignored).
#     - As soon as K non-empty sentences are available, emit one chunk.
#     - Emitted chunk has all '.' removed (if strip_dots=True).
#     - Trailing content with <K sentences is retained and NOT sent.
#     """
#     __slots__ = ("_buf", "_accum", "_k", "_strip_dots")

#     def __init__(self, sentences_per_chunk: int = 3, strip_dots: bool = True) -> None:
#         self._buf: str = ""
#         self._accum: list[str] = []
#         self._k = max(1, int(sentences_per_chunk))
#         self._strip_dots = bool(strip_dots)

#     def feed(self, text: str) -> list[str]:
#         """
#         Add text; return 0..N chunks, each containing exactly K sentences.
#         """
#         if not text:
#             return []
#         self._buf += text
#         out: list[str] = []

#         # Extract sentences strictly by '.' and collect non-empty ones.
#         while True:
#             idx = self._buf.find(".")
#             if idx == -1:
#                 break

#             # Extract content BEFORE the '.'; advance buffer past the '.'
#             raw = self._buf[:idx]
#             self._buf = self._buf[idx + 1 :]

#             # Normalize whitespace; skip empty sentences (handles '...').
#             sent = " ".join(raw.split()).strip()
#             if sent:
#                 self._accum.append(sent)

#             # Emit chunks as long as we have K sentences accumulated
#             while len(self._accum) >= self._k:
#                 chunk = " ".join(self._accum[: self._k])
#                 del self._accum[: self._k]
#                 if self._strip_dots and "." in chunk:
#                     chunk = chunk.replace(".", "")
#                 out.append(chunk)

#         return out

#     def flush_unterminated(self) -> str:
#         """
#         Return remaining unterminated content (caller decides whether to TTS it),
#         and clear internal state.
#         """
#         rem_parts: list[str] = []
#         if self._accum:
#             rem_parts.append(" ".join(self._accum))
#         if self._buf:
#             rem_parts.append(self._buf)
#         rem = " ".join(" ".join(rem_parts).split()).strip()
#         self._accum.clear()
#         self._buf = ""
#         return rem

# tts_stt/chunker.py
import re

class SentenceChunker:
    """
    Yields a chunk for every sentence that ends with '.' or '!'.
    - Non-greedy; emits as soon as a terminator appears.
    - Keeps the terminator (better prosody).
    - Trailing partial sentence stays buffered until completed.
    """
    __slots__ = ("_buf",)
    _SENT_RE = re.compile(r"(.*?)([.!]+)")  # change to [.!?]+ if you want '?' too

    def __init__(self) -> None:
        self._buf: str = ""

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        self._buf += text
        out: list[str] = []
        pos = 0
        for m in self._SENT_RE.finditer(self._buf):
            sent = (m.group(1) + m.group(2)).strip()
            pos = m.end()
            sent = " ".join(sent.split())
            if sent:
                out.append(sent)
        self._buf = self._buf[pos:]
        return out

    def flush_unterminated(self) -> str:
        rem = " ".join(self._buf.split()).strip()
        self._buf = ""
        return rem
