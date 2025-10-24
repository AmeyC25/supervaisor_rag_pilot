from pathlib import Path
import torch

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

    def __init__(self, min_chunk_words: int = 1, max_chunk_words: int = 11) -> None:
        self._buf: str = ""
        self._short_sentence_buffer: str = ""
        self._accumulated: str = ""
        self._SENT_RE = re.compile(r"(.*?)([.!?\n]+)")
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
            
            # if word_count < 3:
            #     self._short_sentence_buffer += cleaned_sent + " "
            #     pos = m.end()
            #     continue
            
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
    
SPEAKER = 0
MAX_AUDIO_LENGTH_MS = 110_000
TEMPERATURE = 1.15
TOPK = 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ASSETS_DIR = Path(__file__).parent / "audios"

transcripts = [


    "That's a great question, Both have excellent zoom but they excel in different ways",
    "The Pixel 9 Pro XL often uses its AI to produce incredibly sharp digitally enhanced zoom photos, the iphone 15 pro on the other hand is known for its high quality optical zoom",
    "Could you clarify what products are you interested in",
    "Would you like to know about its ingredients or price",

]
speakers = [0, 0, 0, 0]

audio_paths = [

    str(ASSETS_DIR / "Bot2.wav"),
    str(ASSETS_DIR / "Bot3.wav"),
    str(ASSETS_DIR / "bot4.wav"),
    str(ASSETS_DIR / "BOT5.wav")
]

for path in audio_paths:
    if not Path(path).exists():
        print(f"Warning: Audio file {path} does not exist.")
