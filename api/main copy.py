from __future__ import annotations
from huggingface_hub import login
import os, sys, types, importlib.machinery

token = os.getenv("HUGGINGFACE_HUB_TOKEN")
if token:
    login(token=token, add_to_git_credential=True)

from huggingface_hub import hf_hub_download
print("Downloading CSM Model")
print(hf_hub_download('sesame/csm-1b','model.safetensors', token=os.getenv('HUGGINGFACE_HUB_TOKEN')))


import asyncio
import json
import base64
import logging
import threading
import queue as std_queue  # For thread-safe queues
from typing import Optional, List
import numpy as np
from scipy.signal import resample  # For resampling
import io
import soundfile as sf  # pip install soundfile
from RealtimeSTT import AudioToTextRecorder  # pip install RealtimeSTT

from typing import Optional
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel  # FastWhisper (fallback, not used in voice)

from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.config import MODEL_EMBED
from rag_pipeline.knowledge import load_product_docs_from_json
from enhanced_knowledge_base import create_comprehensive_knowledge_base
from rag_pipeline.pipeline import EnhancedPipeline
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory

from .schemas import ChatRequest, SessionResponse, HealthResponse
from .session_manager import SessionStore

from tts_stt.chunker import SentenceChunker
from tts_stt.stt import stt_function
from tts_stt.tts import tts_stream
from tts_stt.utils import CONTEXT_SEGMENTS
import base64
import struct  # For metadata packing

app = FastAPI(title="RAG Pipeline API", version="1.0.0")
# Optional CORS - adjust as needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    shared_index: Optional[EnhancedVectorIndex] = None
    session_store: Optional[SessionStore] = None


state = AppState()
device ="cuda"

# Logging setup
logger = logging.getLogger("voice-server")
logger.setLevel(logging.INFO)

# Quick replies (adapt phrases to your RAG style)
QUICK_REPLY_PHRASES = ["On it.", "Got it — checking that.", "One sec."]
QUICK_REPLY_WAVS: dict[str, bytes] = {}
logger.info("Quick reply phrases set up. and context segments loaded."
)
for key in CONTEXT_SEGMENTS:
    # testing if audio paths exist
    print(f"Context segment loaded: {key.text[:30]}...")
# Your SYSTEM_PROMPT (hardcode or load from RAG config; using example from old server)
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

import time, uuid
import contextlib
from contextlib import aclosing
from starlette.websockets import WebSocketState
import asyncio
import json
import logging

TURN_TIMEOUT_SEC = 60  # hard cap per turn to avoid "forever" turns

def _trim_messages(messages: list, max_len: int = 40) -> None:
    if len(messages) > max_len:
        del messages[:-max_len]

async def send_json_safe(ws: WebSocket, payload: dict, lock: asyncio.Lock, logger: logging.Logger) -> bool:
    if ws.client_state != WebSocketState.CONNECTED:
        return False
    try:
        async with lock:
            await ws.send_json(payload)
        return True
    except Exception as e:
        logger.warning("send_json_failed", exc_info=e)
        return False

async def send_text_safe(ws: WebSocket, text: str, lock: asyncio.Lock, logger: logging.Logger) -> bool:
    if ws.client_state != WebSocketState.CONNECTED:
        return False
    try:
        async with lock:
            await ws.send_text(text)
        return True
    except Exception as e:
        logger.warning("send_text_failed", exc_info=e)
        return False

async def q_put_or_drop(q: asyncio.Queue, item, name: str, logger: logging.Logger):
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        logger.warning("queue_full_drop", extra={"queue": name})


# Adapted from old: Resample helper
def decode_and_resample(audio_data: bytes, original_sample_rate: int, target_sample_rate: int = 16000) -> bytes:
    if not audio_data:
        return b""
    if original_sample_rate == target_sample_rate:
        return audio_data
    try:
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        num_target_samples = int(len(audio_np) * target_sample_rate / original_sample_rate)
        resampled_audio = resample(audio_np, num_target_samples)
        resampled_audio = np.clip(np.round(resampled_audio), -32768, 32767).astype(np.int16)
        return resampled_audio.tobytes()
    except Exception as e:
        logger.error(f"Resampling error: {e}")
        return b''

# Warm quick replies at startup
async def synthesize_quick_wavs():
    for phrase in QUICK_REPLY_PHRASES:
        wav_bytes = b""
        async for wav in tts_stream(phrase, segments=CONTEXT_SEGMENTS):
            if wav:
                wav_bytes = wav
                break
        QUICK_REPLY_WAVS[phrase] = wav_bytes

# Adapted from old: Quick reply heuristic
def generate_quick_reply_text(transcript: str) -> str:
    if len(transcript) < 20:
        return "On it."
    elif "price" in transcript.lower() or "cost" in transcript.lower():
        return "Looking up prices now."
    else:
        return "Got it — checking that."

# Adapted from old: Barge-in policy (simple; expand if needed)
async def decide_accept_bargein(messages: list, transcript_snippet: str) -> bool:
    system_prompt = next((m.get("content", "").lower() for m in messages if m.get("role") == "system"), "")
    if "do not accept interruptions" in system_prompt:
        return False
    if any(k in transcript_snippet.lower() for k in ("don't interrupt", "wait")):
        return False
    return True


def build_shared_index() -> EnhancedVectorIndex:
    index = EnhancedVectorIndex(MODEL_EMBED)
    # Prefer project root product.json
    root_dir = os.path.dirname(os.path.dirname(__file__))
    product_json_path = os.path.join(root_dir, "product.json")
    if os.path.exists(product_json_path):
        product_docs = load_product_docs_from_json(product_json_path)
    else:
        product_docs = create_comprehensive_knowledge_base()
    index.add_product_docs(product_docs)
    index.build()
    return index


def pipeline_factory(*, cache: SemanticCache, memory: Memory) -> EnhancedPipeline:
    assert state.shared_index is not None, "Shared index not initialized"
    return EnhancedPipeline(state.shared_index, cache, memory)


@app.on_event("startup")
async def on_startup():
    state.shared_index = build_shared_index()
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)
    await synthesize_quick_wavs()  # Warm quick replies


@app.get("/healthz", response_model=HealthResponse)
async def healthz():
    return HealthResponse()


@app.post("/sessions", response_model=SessionResponse)
async def create_session():
    assert state.session_store is not None
    session_id = await state.session_store.create()
    return SessionResponse(session_id=session_id)


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    assert state.session_store is not None
    deleted = await state.session_store.delete(session_id)  
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return JSONResponse({"deleted": True})


def _require_session(session_id: Optional[str]):
    if not session_id:
        raise HTTPException(status_code=401, detail="Missing X-Session-Id")


@app.post("/chat")
async def chat(req: ChatRequest, x_session_id: Optional[str] = Header(None)):
    assert state.session_store is not None
    _require_session(x_session_id)
    session = await state.session_store.get(x_session_id)  # type: ignore[arg-type]
    if not session:
        raise HTTPException(status_code=401, detail="Invalid session")
    try:
        result = session.pipeline.handle(req.query)
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    # Accept early to read headers/query
    await websocket.accept()
    try:
        session_id = websocket.headers.get("X-Session-Id") or websocket.query_params.get("session_id")
        if not session_id:
            await websocket.close(code=1008)  # Policy violation
            return

        assert state.session_store is not None
        session = await state.session_store.get(session_id)
        if not session:
            await websocket.close(code=1008)
            return

        queue: asyncio.Queue[str] = asyncio.Queue()
        tokens_sent = {"n": 0}

        def stream_callback(token: str):
            # Thread-safe enqueue into asyncio loop
            try:
                loop.call_soon_threadsafe(queue.put_nowait, token)
                # Track that we streamed something
                def _inc():
                    tokens_sent["n"] += 1
                loop.call_soon_threadsafe(_inc)
            except Exception:
                pass

        loop = asyncio.get_event_loop()

        async def producer():
            # Run blocking pipeline in a thread, streaming tokens via queue
            await loop.run_in_executor(None, session.pipeline.handle, """""",)  # placeholder to bind signature

        # Actually run pipeline with real query by receiving first message from client (optional)
        # For raw token stream, we don't expect incoming messages; use ?q= in query if desired
        query = websocket.query_params.get("q")
        if not query:
            # If client sends a message as first frame, treat as query
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.05)
                query = msg
            except Exception:
                query = ""
        if not query:
            await websocket.close(code=1008)
            return

        # Start pipeline in executor
        def run_pipeline():
            result = session.pipeline.handle(query, stream_callback=stream_callback)
            # If no tokens streamed (e.g., cache hit), send final answer
            if tokens_sent["n"] == 0:
                final_stream = result.get("answer_stream") or [result.get("answer", "")]
                for part in final_stream:
                    try:
                        loop.call_soon_threadsafe(queue.put_nowait, str(part))
                    except Exception:
                        break

        task = loop.run_in_executor(None, run_pipeline)

        # Forward tokens to client until executor finishes
        while True:
            # Send tokens as they arrive; exit when worker is done and queue drained
            if task.done() and queue.empty():
                break
            try:
                token = await asyncio.wait_for(queue.get(), timeout=0.05)
                await websocket.send_text(token)
            except asyncio.TimeoutError:
                pass

        await websocket.close(code=1000)

    except WebSocketDisconnect:
        # Client disconnected; nothing to do
        return
    except Exception:
        try:
            await websocket.close(code=1011)
        except Exception:
            pass

@app.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("voice_ws.accepted")

    # Resolve loop BEFORE any thread uses it
    loop = asyncio.get_running_loop()

    # Session guard
    session_id = websocket.headers.get("X-Session-Id") or websocket.query_params.get("session_id")
    if not session_id:
        await websocket.close(code=1008)
        return
    assert state.session_store is not None
    session = await state.session_store.get(session_id)
    if not session:
        await websocket.close(code=1008)
        return

    # Per-connection state
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    ws_send_lock = asyncio.Lock()
    transcripts_q: asyncio.Queue[str] = asyncio.Queue(maxsize=4)    # bounded
    events_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)      # bounded
    cancel_tts_event = asyncio.Event()
    stop_event = asyncio.Event()  # global stop for this connection

    recorder = None
    recorder_ready = threading.Event()
    recorder_stop = threading.Event()

    # -------- Task 1: LLM + TTS worker --------
    async def llm_worker_main():
        logger.info("llm_worker.start")
        current_turn_task: Optional[asyncio.Task] = None

        async def handle_turn(transcript: str):
            turn_id = uuid.uuid4().hex[:8]
            t0 = time.perf_counter()
            _trim_messages(messages)

            # Immediately echo the user transcript
            if not await send_json_safe(websocket, {"type": "user_transcript", "data": transcript}, ws_send_lock, logger):
                stop_event.set(); return

            # Quick reply (text + optional prewarmed wav)
            quick_text = generate_quick_reply_text(transcript)
            if not await send_json_safe(websocket, {"type": "text_chunk", "data": quick_text}, ws_send_lock, logger):
                stop_event.set(); return
            wav = QUICK_REPLY_WAVS.get(quick_text) or b""
            if wav:
                if not await send_json_safe(websocket, {"type": "audio_chunk", "data": base64.b64encode(wav).decode("utf-8")}, ws_send_lock, logger):
                    stop_event.set(); return

            # Stream from pipeline in executor
            queue: asyncio.Queue[str] = asyncio.Queue()
            tokens_seen = asyncio.Event()
            chunker = SentenceChunker()

            def stream_callback(token: str):
                def _put():
                    try:
                        queue.put_nowait(token)
                        tokens_seen.set()
                    except asyncio.QueueFull:
                        # unlikely since unbounded here; keep safe
                        pass
                loop.call_soon_threadsafe(_put)

            def run_pipeline():
                try:
                    result = session.pipeline.handle(transcript, stream_callback=stream_callback)
                    # If nothing streamed, fall back to answer_stream/answer
                    if not tokens_seen.is_set():
                        final_stream = result.get("answer_stream") or [result.get("answer", "")]
                        for part in final_stream:
                            loop.call_soon_threadsafe(queue.put_nowait, str(part))
                except Exception as e:
                    logger.exception("pipeline_error")
                    # Signal error into stream so the loop can end gracefully
                    loop.call_soon_threadsafe(queue.put_nowait, "__ERROR__")

            task = loop.run_in_executor(None, run_pipeline)

            # Drain tokens and TTS them sentence-by-sentence
            full_answer_parts: list[str] = []
            try:
                start = time.perf_counter()
                while True:
                    # safety exit
                    if stop_event.is_set(): break
                    # allow per-turn timeout
                    if (time.perf_counter() - start) > TURN_TIMEOUT_SEC:
                        logger.warning("turn_timeout", extra={"turn_id": turn_id})
                        break
                    if task.done() and queue.empty():
                        break
                    try:
                        token = await asyncio.wait_for(queue.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue

                    if token == "__ERROR__":
                        await send_json_safe(websocket, {"type": "error", "data": "internal_error"}, ws_send_lock, logger)
                        break

                    if not token:
                        continue

                    # Stream text to client UI
                    if not await send_json_safe(websocket, {"type": "text_chunk", "data": token}, ws_send_lock, logger):
                        stop_event.set(); break

                    full_answer_parts.append(token)
                    ready_sentences = chunker.feed(token)

                    # Voice out completed sentences
                    for sentence in ready_sentences:
                        if cancel_tts_event.is_set() or stop_event.is_set():
                            break
                        try:
                            # Ensure the async generator is closed on cancellation
                            async with aclosing(tts_stream(sentence, segments=CONTEXT_SEGMENTS)) as gen:
                                async for audio_bytes in gen:
                                    if cancel_tts_event.is_set() or stop_event.is_set():
                                        break
                                    if not await send_json_safe(
                                        websocket,
                                        {"type": "audio_chunk", "data": base64.b64encode(audio_bytes).decode("utf-8")},
                                        ws_send_lock, logger):
                                        stop_event.set(); break
                        except Exception:
                            logger.exception("tts_stream_error")
                            break

                # Flush leftover partial sentence at the end (if not cancelled)
                if not cancel_tts_event.is_set() and not stop_event.is_set():
                    tail = chunker.flush_unterminated()
                    if tail:
                        try:
                            async with aclosing(tts_stream(tail, segments=CONTEXT_SEGMENTS)) as gen:
                                async for audio_bytes in gen:
                                    if cancel_tts_event.is_set() or stop_event.is_set():
                                        break
                                    if not await send_json_safe(
                                        websocket,
                                        {"type": "audio_chunk", "data": base64.b64encode(audio_bytes).decode("utf-8")},
                                        ws_send_lock, logger):
                                        stop_event.set(); break
                        except Exception:
                            logger.exception("tts_stream_tail_error")

                final_text = "".join(full_answer_parts).strip()
                await send_json_safe(websocket, {"type": "assistant_transcript", "data": final_text}, ws_send_lock, logger)
                await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)
                messages.append({"role": "user", "content": transcript})
                messages.append({"role": "assistant", "content": final_text})
                _trim_messages(messages)

            except Exception:
                logger.exception("handle_turn_error")
            finally:
                cancel_tts_event.clear()
                dt = time.perf_counter() - t0
                logger.info("turn_done", extra={"turn_id": turn_id, "latency_ms": int(dt*1000)})

        current_turn_task = None

        while not stop_event.is_set():
            transcript = await transcripts_q.get()
            if transcript is None:   # sentinel
                break
            transcript = transcript.strip()
            if not transcript:
                continue

            # Barge-in: cancel prior turn
            if current_turn_task and not current_turn_task.done():
                cancel_tts_event.set()
                current_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(current_turn_task, timeout=1.0)

            current_turn_task = asyncio.create_task(handle_turn(transcript))

        logger.info("llm_worker.stop")

    # -------- Task 2: Event sender --------
    async def event_sender():
        logger.info("event_sender.start")
        while not stop_event.is_set():
            evt = await events_q.get()
            if evt is None:
                break

            # Handle barge-in decision here
            if evt.get("type") == "vad_start":
                accept = await decide_accept_bargein(messages, "")
                if accept:
                    cancel_tts_event.set()
                    await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)
                    await send_json_safe(websocket, evt, ws_send_lock, logger)
                else:
                    await send_json_safe(websocket, {"type": "vad_ignored"}, ws_send_lock, logger)
                continue

            if not await send_json_safe(websocket, evt, ws_send_lock, logger):
                stop_event.set()
                break
        logger.info("event_sender.stop")

    # -------- Task 3: Recorder thread --------
    def recorder_worker(loop_):
        nonlocal recorder
        try:
            rec = AudioToTextRecorder(
                model="base.en",
                device="cpu",
                realtime_model_type="tiny.en",
                language="en",
                enable_realtime_transcription=True,
                use_main_model_for_realtime=False,
                realtime_processing_pause=0.15,
                init_realtime_after_seconds=0.2,
                silero_sensitivity=0.4,
                webrtc_sensitivity=3,
                post_speech_silence_duration=0.6,
                min_length_of_recording=0.8,
                min_gap_between_recordings=0.0,
                silero_deactivity_detection=True,
                early_transcription_on_silence=0.25,
                use_microphone=False,
                spinner=False,
                on_realtime_transcription_update=lambda txt: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "realtime", "data": txt}, "events", logger), loop_),
                on_vad_start=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "vad_start"}, "events", logger), loop_),
                on_vad_stop=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "vad_stop"}, "events", logger), loop_),
                on_recording_start=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "recording_start"}, "events", logger), loop_),
                on_recording_stop=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "recording_stop"}, "events", logger), loop_),
            )
            recorder = rec
            recorder_ready.set()
            def full_sentence_callback(text: str):
                asyncio.run_coroutine_threadsafe(q_put_or_drop(transcripts_q, text, "transcripts", logger), loop_)
                asyncio.run_coroutine_threadsafe(q_put_or_drop(events_q, {"type": "fullSentence", "data": text}, "events", logger), loop_)
            while not recorder_stop.is_set():
                try:
                    rec.text(full_sentence_callback)
                except Exception as e:
                    logger.error(f"Recorder error: {e}")
                    break
        finally:
            recorder_ready.set()  # ensure not to block if init failed

    recorder_thread = threading.Thread(target=recorder_worker, args=(loop,), daemon=True)
    recorder_thread.start()

    # -------- Task 4: Audio receiving loop --------
    try:
        # Wait (briefly) for recorder to be ready (or error out)
        recorder_ready.wait(timeout=2.0)

        # Launch background tasks
        llm_task = asyncio.create_task(llm_worker_main())
        event_task = asyncio.create_task(event_sender())

        # Receive audio frames
        while not stop_event.is_set():
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                logger.info("voice_ws.client_disconnected")
                break
            except Exception as e:
                logger.error(f"voice_ws.receive_error: {e}")
                break

            if message["type"] == "websocket.disconnect":
                break

            if message["type"] == "websocket.receive":
                if "bytes" not in message or message["bytes"] is None:
                    # Ignore text frames or empty
                    continue
                raw = message["bytes"]
                if len(raw) < 4:
                    logger.debug("frame_too_small")
                    continue

                md_len = int.from_bytes(raw[:4], "little", signed=False)
                if md_len > len(raw) - 4:
                    logger.warning("bad_metadata_length", extra={"md_len": md_len, "frame_len": len(raw)})
                    continue

                meta_json = raw[4:4+md_len].decode("utf-8", errors="ignore") if md_len else ""
                chunk = raw[4+md_len:]
                try:
                    metadata = json.loads(meta_json) if meta_json else {}
                except json.JSONDecodeError:
                    logger.warning("bad_metadata_json")
                    metadata = {}

                sample_rate = int(metadata.get("sampleRate", 16000))
                if sample_rate != 16000:
                    chunk = decode_and_resample(chunk, sample_rate)

                if recorder and chunk:
                    try:
                        recorder.feed_audio(chunk, original_sample_rate=16000)
                    except Exception as e:
                        logger.error(f"recorder.feed_audio_error: {e}")
                        # keep listening

    finally:
        # Cleanup
        stop_event.set()
        cancel_tts_event.set()
        try:
            transcripts_q.put_nowait(None)
        except Exception:
            pass
        try:
            events_q.put_nowait(None)
        except Exception:
            pass

        recorder_stop.set()
        if recorder:
            try:
                recorder.shutdown()
            except Exception:
                pass
        if recorder_thread.is_alive():
            recorder_thread.join(timeout=2.0)

        # Cancel background tasks
        for t in [locals().get("llm_task"), locals().get("event_task")]:
            if t:
                t.cancel()
        try:
            await asyncio.gather(*[t for t in [locals().get("llm_task"), locals().get("event_task")] if t], return_exceptions=True)
        except Exception:
            pass

        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(Exception):
                await websocket.close(code=1000)
        logger.info("voice_ws.cleaned_up")
