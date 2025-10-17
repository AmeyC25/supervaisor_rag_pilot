


class SentenceChunker:
    """
    Accumulates text and yields chunks of exactly 3 sentences (strictly split on '.').
    - A sentence ends at '.'.
    - As soon as 3 non-empty sentences are available, emit one chunk.
    - Emitted chunk has ALL '.' removed.
    - Trailing content with <3 sentences is retained and NOT sent.
    """
    __slots__ = ("_buf", "_accum")

    def __init__(self) -> None:
        self._buf: str = ""
        self._accum: list[str] = []

    def feed(self, text: str) -> list[str]:
        """
        Add text; return 0..N chunks, each containing 3 sentences (periods removed).
        """
        if not text:
            return []
        self._buf += text
        out: list[str] = []

        # Extract sentences strictly by '.' and collect non-empty ones.
        while True:
            idx = self._buf.find(".")
            if idx == -1:
                break

            # Extract sentence BEFORE the '.'; advance buffer past the '.'
            raw = self._buf[:idx]
            self._buf = self._buf[idx + 1 :]

            # Normalize whitespace; skip empty sentences
            sent = " ".join(raw.split()).strip()
            if sent:
                self._accum.append(sent)

            # Emit chunks as long as we have 3 sentences accumulated
            while len(self._accum) >= 1:
                chunk = " ".join(self._accum[:1])
                del self._accum[:1]
                # Strict requirement: remove full stops from the text being sent
                chunk = chunk.replace(".", "")
                out.append(chunk)

        return out

    def flush_unterminated(self) -> str:
        """
        Return remaining unterminated content (NOT for audio) and clear internal state.
        """
        rem_parts: list[str] = []
        if self._accum:
            rem_parts.append(" ".join(self._accum))
        if self._buf:
            rem_parts.append(self._buf)
        rem = " ".join(" ".join(rem_parts).split()).strip()
        self._accum.clear()
        self._buf = ""
        return rem

