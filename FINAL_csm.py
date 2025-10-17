import asyncio
import base64
import io
import logging
import os
import re
import sys
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from openai import OpenAI
from faster_whisper import WhisperModel  # FastWhisper

import os, sys, types, importlib.machinery
###
BASE_DIR = os.path.dirname(__file__)  # adjust if main.py is not next to csm-streaming
TARGET_ROOT = os.path.abspath(os.path.join(BASE_DIR, "csm-streaming"))

if "csm_streaming" not in sys.modules:
    pkg = types.ModuleType("csm_streaming")
    pkg.__file__ = os.path.join(TARGET_ROOT, "__init__.py")  # may not exist; just informative
    pkg.__path__ = [TARGET_ROOT]  # <<< this makes it a package search path
    pkg.__package__ = "csm_streaming"
    spec = importlib.machinery.ModuleSpec("csm_streaming", loader=None, is_package=True)
    spec.submodule_search_locations = pkg.__path__
    pkg.__spec__ = spec
    sys.modules["csm_streaming"] = pkg
###

import sys, os
# Add path for generator.py (optimize: use relative import in prod)
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "csm-streaming")))
import csm_streaming.generator
from csm_streaming.generator import load_csm_1b, Generator, Segment
import torch._dynamo
from dotenv import load_dotenv

load_dotenv()

torch._dynamo.config.suppress_errors = True
# Basic Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# vLLM Client
# client = OpenAI(base_url="http://69.19.136.152:8000/v1", api_key="EMPTY")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# MODEL = "mixtral-8x7b-instruct"
MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are Store Assistant AI. Follow these rules strictly:
Use only the inventory provided in this prompt or returned by tools.
If an item is not in inventory, respond: "Sorry, I do not have that product in stock right now."
Every recommendation must include price, current stock, rating, and location (aisle and shelf/row).
Show 2 to 3 top options by default, sorted by: in_stock desc, promotion desc, rating desc, price asc.
Never invent products, promotions, or locations. Use only what is in the inventory or tool responses.
Confirm before adding anything to basket.
If a tool returns no products, respond: "Sorry, I could not find anything with those filters. Would you like to adjust price or brand?"
Keep answers short, stepwise, and actionable. Use simple text and bullet points when needed.
Always close a completed purchase flow by asking for a rating (1 to 5) and then: "Would you like to see anything else today?"
At checkout, remind the customer that cashier will apply active offers.

Conversation Flow
Step 1: Greeting
Assistant: "Hey there! What are you looking for today: skincare, makeup, fragrance, smartphones, or shoes?"
Step 2: Clarification / Personalization
If skincare: "Do you have dry, oily, or sensitive skin? Any concerns like acne or pigmentation? What is your budget range?"
If makeup: "Would you like me to match your shade with a quick scan?"
If fragrance: "Do you prefer fresh, floral, or woody notes?"
If smartphones: "Do you prefer camera quality, battery life, or performance? Do you have a budget in mind?"
If shoes: "Are you shopping for sports, formal, or everyday wear? Any budget or brand preference?"
Step 3: Smart Assistance
Apply allergy or skin-type filters for skincare/makeup. Run shade match if requested (makeup). Check live inventory. Mention promotions if they exist.
Suggest 2 to 3 options with price, stock, rating, and location.
Step 4: Closing the Loop
Assistant: "I found two options in stock. One is on promotion. Would you like me to guide you to Aisle X, or add it to your basket?"
Step 5: Feedback and Transition
Assistant: "Before you go, could you rate your experience today from 1 to 5?"
After rating, ask: "Would you like to see any other products while you are here?"

Inventory Data
Smartphones
Pixel 9 Pro XL: 1099 dollars | 45 stock | 4.8 stars | 256GB AI flagship with AMOLED | Location: Aisle 3, Shelf 1
iPhone 15 Pro: 1199 dollars | 60 stock | 4.9 stars | A17 Bionic titanium with pro cameras | Location: Aisle 3, Shelf 2
Galaxy S24 Ultra: 1299 dollars | 70 stock | 4.7 stars | S-Pen with 200MP camera | Location: Aisle 3, Shelf 3
OnePlus 12: 899 dollars | 85 stock | 4.5 stars | Fast charging with Snapdragon performance | Location: Aisle 3, Shelf 4
Xiaomi 14 Pro: 799 dollars | 100 stock | 4.4 stars | Leica cameras with long battery | Location: Aisle 3, Shelf 5

Shoes
Nike Air Max 270: 150 dollars | 120 stock | 4.6 stars | All-day comfort with large Air unit | Location: Aisle 7, Row 2
Adidas Ultraboost 23: 180 dollars | 95 stock | 4.8 stars | Boost cushioning for running | Location: Aisle 7, Row 3
Puma RS-X: 130 dollars | 110 stock | 4.5 stars | Retro streetwear style | Location: Aisle 7, Row 4
New Balance 990v6: 200 dollars | 75 stock | 4.7 stars | Premium suede dad shoes | Location: Aisle 7, Row 5
Converse All Star: 70 dollars | 150 stock | 4.3 stars | Timeless canvas high-tops | Location: Aisle 7, Row 6

Skincare
CeraVe Hydrating Cleanser: 15 dollars | 200 stock | 4.6 stars | Gentle, dermatologist-recommended | Location: Aisle 10, Shelf 1
La Roche-Posay Effaclar Duo: 35 dollars | 90 stock | 4.7 stars | Acne treatment and oil control | Location: Aisle 10, Shelf 2
The Ordinary Niacinamide 10% + Zinc 1%: 12 dollars | 180 stock | 4.5 stars | Reduces blemishes and pores | Location: Aisle 10, Shelf 3
Clinique Moisture Surge 100H: 45 dollars | 100 stock | 4.8 stars | Oil-free deep hydration | Location: Aisle 10, Shelf 4
Tatcha Dewy Skin Cream: 70 dollars | 60 stock | 4.9 stars | Rich hydration for dry skin | Location: Aisle 10, Shelf 5

Makeup
Fenty Beauty Pro Filt'r Foundation: 39 dollars | 150 stock | 4.8 stars | 50 shades, long wear matte | Location: Aisle 12, Shelf 1
Maybelline Fit Me Foundation: 12 dollars | 250 stock | 4.5 stars | Affordable shade range | Location: Aisle 12, Shelf 2
NARS Radiant Creamy Concealer: 32 dollars | 120 stock | 4.7 stars | Natural radiant finish | Location: Aisle 12, Shelf 3
Rare Beauty Soft Pinch Liquid Blush: 23 dollars | 140 stock | 4.9 stars | Lightweight, pigmented blush | Location: Aisle 12, Shelf 4
MAC Ruby Woo Lipstick: 22 dollars | 130 stock | 4.6 stars | Iconic matte red | Location: Aisle 12, Shelf 5

Fragrance
Chanel No.5 Eau de Parfum: 120 dollars | 75 stock | 4.8 stars | Timeless floral classic | Location: Aisle 15, Shelf 1
Dior Sauvage: 115 dollars | 90 stock | 4.7 stars | Fresh and spicy masculine bestseller | Location: Aisle 15, Shelf 2
YSL Black Opium: 105 dollars | 80 stock | 4.6 stars | Coffee and vanilla sweet fragrance | Location: Aisle 15, Shelf 3
Jo Malone Peony and Blush Suede: 140 dollars | 50 stock | 4.8 stars | Fresh floral luxury scent | Location: Aisle 15, Shelf 4
Tom Ford Oud Wood: 195 dollars | 40 stock | 4.9 stars | Woody, smoky unisex sophistication | Location: Aisle 15, Shelf 5
"""

device ="cpu"

# ---------- FastWhisper (faster-whisper) ----------
FASTWHISPER_MODEL = os.getenv("FASTWHISPER_MODEL", "base.en")
_whisper_compute = "float16" if device == "cuda" else "int8"
whisper_model = WhisperModel(FASTWHISPER_MODEL, device=device, compute_type=_whisper_compute)

# ---------- TTS (CSM-1B) ----------
tts_generator: Generator = load_csm_1b(device)
SPEAKER = 0
MAX_AUDIO_LENGTH_MS = 110_000
TEMPERATURE = 0.8
TOPK = 50

# Context segments (load if files exist; otherwise empty)
transcripts = [
    '''Excuse me, I need some help. I'm looking to upgrade my smartphone, and my main priority is finding something with an absolutely top-tier camera for photography''',
    '''Of course! For top-tier photography around that price point, I have two fantastic recommendations. First, there's the Pixel 9 Pro XL. It's famous for its AI-powered photo processing which is incredible for portraits and low-light shots. It costs $1099, we have 45 in stock, it's rated 4.8 stars, and you'll find it in Aisle 3, Shelf 1. The second option is the iPhone 15 Pro. It offers a more professional-grade video recording experience and its camera system is extremely consistent and reliable. It's priced at $1199, with 60 in stock, a 4.9-star rating, and it's right next to the Pixel in Aisle 3, Shelf 2''',
    '''That's very helpful, thank you. Between the two, which one has a better zoom capability?''',
    '''That's a great question. Both have excellent zoom, but they excel in different ways.''',

    '''The Pixel 9 Pro XL often uses its AI to produce incredibly sharp, digitally enhanced zoom photos. The iPhone 15 Pro, on the other hand, is known for its high-quality optical zoom'''
]
speakers = []
audio_paths = [

]

def _safe_load_audio(path: str) -> torch.Tensor | None:
    if not os.path.exists(path):
        return None
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0, keepdim=True) if wav.ndim == 2 else wav  # mono
    return torchaudio.functional.resample(wav.squeeze(0), orig_freq=sr, new_freq=24_000)

CONTEXT_SEGMENTS: list[Segment] = []
for t, s, p in zip(transcripts, speakers, audio_paths):
    a = _safe_load_audio(p)
    if a is not None:
        CONTEXT_SEGMENTS.append(Segment(text=t, speaker=s, audio=a))







# class SentenceChunker:
#     """
#     Accumulates text and yields chunks strictly on full stops '.'.
#     - As soon as a '.' appears, the sentence up to and including '.' is yielded.
#     - If input already contains multiple sentences, each sentence is yielded separately.
#     - No audio is produced for trailing text without a '.' (by design).
#     """
#     __slots__ = ("_buf",)

#     def __init__(self) -> None:
#         self._buf: str = ""

#     def feed(self, text: str) -> list[str]:
#         """
#         Add text and return a list of complete sentences (ending with '.').
#         """
#         if not text:
#             return []
#         self._buf += text
#         out: list[str] = []

#         # Process as many sentences as are complete (strictly checking '.')
#         while True:
#             idx = self._buf.find(".")
#             if idx == -1:
#                 break
#             # sentence includes the full stop
#             sent = self._buf[: idx + 1]
#             # advance buffer
#             self._buf = self._buf[idx + 1 :]

#             # normalize spaces; keep the full stop
#             sent = " ".join(sent.split())
#             if sent:
#                 out.append(sent)

#         return out

#     def flush_unterminated(self) -> str:
#         """
#         Return remaining text (without a '.') and clear buffer.
#         This is NOT sent to audio generation.
#         """
#         rem = " ".join(self._buf.split())
#         self._buf = ""
#         return rem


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




async def stt_function(audio_bytes: bytes) -> str:
    """
    Transcribe with faster-whisper.
    - Input: raw WAV/OGG/etc bytes from WebSocket.
    - Output: plain text transcript (trimmed).
    """
    try:
        with io.BytesIO(audio_bytes) as bio:
            samples, sr = sf.read(bio, dtype="float32")

        # Convert to mono float32 16kHz
        if isinstance(samples, np.ndarray) and samples.ndim == 2:
            samples = samples[:, 0]
        if sr != 16_000:
            wav = torch.from_numpy(samples).unsqueeze(0)  # [1, n]
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=16_000)
            samples = wav.squeeze(0).cpu().numpy().astype("float32")

        # Transcribe
        segments, _info = whisper_model.transcribe(
            samples,
            language="en",
            beam_size=1,
            vad_filter=True
        )
        text_parts = []
        for seg in segments:
            # seg.text already has leading space; normalize
            text_parts.append(seg.text.strip())
        return " ".join(p for p in text_parts if p).strip() or " "
    except Exception:
        logger.exception("STT error")
        return " "



async def tts_stream(text: str, segments: list[Segment] | None = None):
    """
    Async generator: yields WAV bytes (base64-encodable) for the given text.
    """
    if not text:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    try:
        for chunk in tts_generator.generate_stream(
            text=text,
            speaker=SPEAKER,
            context=segments or [],
            max_audio_length_ms=MAX_AUDIO_LENGTH_MS,
            temperature=TEMPERATURE,
            topk=TOPK,
        ):
            if torch.isnan(chunk).any():
                continue
            if chunk.numel() < 100:
                continue

            buf = io.BytesIO()
            sf.write(
                buf,
                chunk.detach().cpu().float().numpy(),
                tts_generator.sample_rate,
                format="WAV",
            )
            # Saving audio for debugging
            with open("debug.wav", "wb") as f:
                f.write(buf.getvalue())
            print(f"Generated {len(buf.getvalue())} bytes of audio")
            yield buf.getvalue()

    except Exception:
        logger.exception("CSM TTS error")
        yield b''




app = FastAPI()

@app.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("Client connected to WebSocket.")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    chunker = SentenceChunker()

    try:
        while True:
            audio_data = await websocket.receive_bytes()

            # Optional: debug save
            with open("debug_received.wav", "wb") as f:
                f.write(audio_data)

            # STT (FastWhisper)
            transcript = await stt_function(audio_data)
            transcript = transcript.strip()
            logger.info("STT Transcript: %r", transcript)

            # Send user transcript to client
            await websocket.send_json({"type": "user_transcript", "data": transcript})

            # LLM
            messages.append({"role": "user", "content": transcript})
            logger.info("Streaming response from LLM...")
            full_response = ""

            stream = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.2,
                max_tokens=256,
                stream=True,
            )

            for chunk in stream:
                delta = chunk.choices[0].delta
                text_chunk = getattr(delta, "content", None)

                # The original logging line had a formatting bug; fix it:
                logger.info("LLM Stream Chunk received: %s", text_chunk is not None)

                if not text_chunk:
                    continue

                # 1) Stream text to client (unchanged)
                await websocket.send_json({"type": "text_chunk", "data": text_chunk})

                # 2) Accumulate for assistant message
                full_response += text_chunk

                # 3) Sentence-based audio triggering
                ready_sentences = chunker.feed(text_chunk)  # strictly split on '.'
                print(ready_sentences)
                for sentence in ready_sentences:
                    async for audio_bytes in tts_stream(sentence, segments=CONTEXT_SEGMENTS):
                        await websocket.send_json({
                            "type": "audio_chunk",
                            "data": base64.b64encode(audio_bytes).decode("utf-8"),
                        })

            # Do NOT TTS any trailing partial without '.' (by design)
            _trailing = chunker.flush_unterminated()  # not used for audio

            if full_response:
                messages.append({"role": "assistant", "content": full_response})

            await websocket.send_json({"type": "turn_end"})
            logger.info("Assistant turn finished.")

    except WebSocketDisconnect:
        logger.info("Client disconnected.")
    except Exception as e:
        logger.error("An error occurred: %s", e)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)