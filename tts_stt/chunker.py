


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
    Refined: Groups sentences into 8-15 word chunks for smoother TTS flow.
    - Buffers shorts (<3 words) and accumulates until threshold.
    - Yields larger, natural-sounding units.
    - Handles questions (? terminator).
    - Flushes small remainders as one chunk.
    """
    __slots__ = ("_buf", "_short_sentence_buffer", "_accumulated", "_SENT_RE", "_URL_RE", "min_chunk_words", "max_chunk_words")
    
    def __init__(self, min_chunk_words: int = 8, max_chunk_words: int = 15) -> None:
        self._buf: str = ""
        self._short_sentence_buffer: str = ""
        self._accumulated: str = ""
        self._SENT_RE = re.compile(r"(.*?)([.!?]+)")
        self._URL_RE = re.compile(r'https?://\S+')
        self.min_chunk_words = min_chunk_words
        self.max_chunk_words = max_chunk_words

    def _clean_sent(self, sent: str) -> str:
        sent = self._URL_RE.sub("[link]", sent)  # Replace with placeholder for context
        sent = re.sub(r'[^\w\s]', '', sent)  # Keep only words and spaces
        sent = re.sub(r'\s+', ' ', sent).strip()
        return sent

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        
        self._buf += text
        out: list[str] = []
        pos = 0
        
        for m in self._SENT_RE.finditer(self._buf):
            raw_sent = m.group(0)
            cleaned_sent = self._clean_sent(raw_sent)
            
            if not cleaned_sent:
                pos = m.end()
                continue

            word_count = len(cleaned_sent.split())
            
            if word_count < 3:
                self._short_sentence_buffer += cleaned_sent + " "
                pos = m.end()
                continue
            
            # Add to accumulated (with shorts)
            to_add = (self._short_sentence_buffer + cleaned_sent).strip()
            self._short_sentence_buffer = ""
            self._accumulated += to_add + " "
            
            # Check thresholds
            accum_words = len(self._accumulated.split())
            if (self.min_chunk_words <= accum_words <= self.max_chunk_words) or (m.end() == len(self._buf)):
                chunk = self._accumulated.strip()
                if len(chunk.split()) >= 3:  # Fallback min size
                    out.append(chunk)
                self._accumulated = ""
            
            pos = m.end()

        # Fallback: If accumulated too long without split, force comma-split
        if self._accumulated and len(self._accumulated.split()) > self.max_chunk_words * 1.5:
            fallback_chunks = [c.strip() for c in re.split(r'(?<=,|\s-\s)', self._accumulated) if c.strip()]
            if len(fallback_chunks) > 1:
                out.extend(fallback_chunks[:-1])  # Add all but last
                self._accumulated = fallback_chunks[-1] + " "  # Keep last for next
            else:
                out.append(self._accumulated.strip())
                self._accumulated = ""

        self._buf = self._buf[pos:]
        return out

    def flush_unterminated(self) -> str:
        rem = self._short_sentence_buffer + self._accumulated + self._buf
        cleaned_rem = self._clean_sent(rem)
        # Always return, even if short (for final chunk)
        self._buf = ""
        self._short_sentence_buffer = ""
        self._accumulated = ""
        return cleaned_rem
    
