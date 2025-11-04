from __future__ import annotations
import os
import io
import re

import time
import uuid
import json
import base64
import functools  # For running sync code in executor

import threading
import contextlib
from typing import Optional, List, Dict, Any, TypedDict
import numpy as np
from huggingface_hub import login
import logging
import asyncio

from io import BytesIO
from elevenlabs.client import ElevenLabs  # NEW: ElevenLabs client

from scipy.signal import resample  # For resampling
# pip install soundfile
from RealtimeSTT import AudioToTextRecorder  # still used for VAD/segmentation only

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse
from starlette.websockets import WebSocketState

from dotenv import load_dotenv

load_dotenv()

from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.config import MODEL_EMBED
from rag_pipeline.knowledge import load_product_docs_from_json
from enhanced_knowledge_base import create_comprehensive_knowledge_base
from rag_pipeline.pipeline import EnhancedPipeline
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory

from .schemas import ChatRequest, SessionResponse, HealthResponse, AppState, StoreJSON
from .session_manager import SessionStore

from tts_stt.chunker import SentenceChunker
# from tts_stt.stt import stt_function
from tts_stt.transcript_fixing import fix_transcript, fix_transcript_audio
from tts_stt.kokoro_tts import kokoro_tts_wav_bytes, chunk_bytes

from .helpers import kokoro_readiness_check, pcm16le_to_wav_bytes

import traceback

##
import wave

##
logger = logging.getLogger("voice-server")
state = AppState()

# ===== NEW: ElevenLabs client =====
ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
if not ELEVEN_API_KEY:
    logger.warning("ELEVENLABS_API_KEY not set; STT will fail.")
eleven = ElevenLabs(api_key=ELEVEN_API_KEY)

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # NEW: Load RAG index
    state.shared_index = build_shared_index()
    
    # Load store JSON for CanvasAgent
    state.store_json = load_store_json()
    
    # Session store will now create sessions with BOTH pipelines
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)
    
    asyncio.get_running_loop().call_later(0.1, kokoro_readiness_check)

    yield

    # Cleanup
    state.shared_index = None
    state.store_json = None
    state.session_store = None

# ------------------------------------------------------------------
# App + logging
# ------------------------------------------------------------------
app = FastAPI(title="Store Agent", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

logger = logging.getLogger("voice-server")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

MIN_WAV_BYTES = 44  # WAV header size

def _valid_wav(b: bytes) -> bool:
    return bool(b) and len(b) > MIN_WAV_BYTES


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
TURN_TIMEOUT_SEC = 60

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

async def q_put_or_drop(q: asyncio.Queue, item, name: str, logger: logging.Logger):
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        logger.warning("queue_full_drop", extra={"queue": name})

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

# ===== NEW: ElevenLabs STT helper =====
async def eleven_transcribe_wav(wav_bytes: bytes, *, tag_audio_events: bool = True, timeout: float = 30.0) -> str:
    """
    Send a single WAV utterance to ElevenLabs STT and return plain text.
    """
    if not wav_bytes:
        return ""
    loop = asyncio.get_running_loop()

    def _call():
        # Model: "scribe_v1". Accepts file-like object.
        resp = eleven.speech_to_text.convert(
            file=BytesIO(wav_bytes),
            model_id="scribe_v1",
            tag_audio_events=tag_audio_events,
        )
        # SDK: either dict-like with ["text"] or object with .text
        return getattr(resp, "text", None) or (resp.get("text") if isinstance(resp, dict) else "")

    try:
        text = await asyncio.wait_for(loop.run_in_executor(None, _call), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("ElevenLabs STT timed out")
        return ""
    except Exception:
        logger.exception("ElevenLabs STT failed")
        return ""
    return (text or "").strip()

# ------------------------------------------------------------------
# RAG pipeline bootstrap (NOW USED)
# ------------------------------------------------------------------
def build_shared_index() -> EnhancedVectorIndex:
    """Loads and builds the RAG vector index."""
    logger.info("Starting to build shared RAG index...")
    index = EnhancedVectorIndex(MODEL_EMBED)
    
    # Find product.json relative to this file
    root_dir = os.path.dirname(os.path.abspath(__file__))
    product_json_path = os.path.join(root_dir, "..", "product.json")
    
    if not os.path.exists(product_json_path):
        logger.error(f"product.json not found at {product_json_path} for RAG")
        logger.info("Using built-in demo dataset for RAG.")
        product_docs = create_comprehensive_knowledge_base()
    else:
        logger.info(f"Loading RAG docs from {product_json_path}")
        product_docs = load_product_docs_from_json(product_json_path)

    if not product_docs:
        raise RuntimeError("No product documents found for RAG index.")
        
    index.add_product_docs(product_docs)
    index.build()
    logger.info(f"Shared RAG index built with {len(product_docs)} documents.")
    return index

# NEW: Function to load the store JSON
def load_store_json() -> StoreJSON:
    """Loads the product.json data."""
    root_dir = os.path.dirname(os.path.abspath(__file__))
    product_json_path = os.path.join(root_dir, "..", "product.json")
    
    store_data: StoreJSON = {}
    if os.path.exists(product_json_path):
        logger.info(f"Loading StoreJSON from {product_json_path}")
        try:
            with open(product_json_path, "r", encoding="utf-8") as f:
                store_data = json.load(f)
            logger.info(f"Loaded {len(store_data.get('products', []))} products from JSON.")
        except Exception as e:
            logger.error(f"Failed to load product.json: {e}")
            raise
    else:
        logger.error(f"product.json not found at {product_json_path}")
        raise FileNotFoundError(f"product.json not found at {product_json_path}")
        
    return store_data

# NEW: Define a type for the combined pipeline object
class SessionPipelines(TypedDict):
    rag_pipeline: EnhancedPipeline
    # canvas_agent: CanvasAgent

# REPLACED: pipeline_factory now creates BOTH pipelines
def pipeline_factory() -> SessionPipelines:
    """Factory to create new RAG and CanvasAgent pipelines for a session."""
    assert state.store_json is not None, "Store JSON not initialized"
    assert state.shared_index is not None, "Shared RAG index not initialized"
    
    rag_cache = SemanticCache()
    rag_memory = Memory()
    rag_pipeline = EnhancedPipeline(state.shared_index, rag_cache, rag_memory)

    return {"rag_pipeline": rag_pipeline}

# ------------------------------------------------------------------
# Health + session mgmt
# ------------------------------------------------------------------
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
    """
    Modified text endpoint to use BOTH pipelines.
    Note: This is non-streaming.
    """
    assert state.session_store is not None
    _require_session(x_session_id)
    session = await state.session_store.get(x_session_id)  # type: ignore[arg-type]
    if not session:
        raise HTTPException(status_code=401, detail="Invalid session")
    
    try:
        rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]

        # 1. Get RAG response (speech)
        loop = asyncio.get_running_loop()
        rag_result = await loop.run_in_executor(
            None, functools.partial(rag_pipeline.handle, req.query)
        )
        speak_text = (rag_result.get("answer", "")).strip()
        canvas_spec_pipeline = (rag_result.get("canvas_spec", ""))
        
        combined_response = {
            "canvas_spec": canvas_spec_pipeline,
            "speak_text": speak_text,
            "rag_metadata": {
                "intent": rag_result.get("intent"),
                "category": rag_result.get("category"),
                "cached": rag_result.get("cached"),
                "tools_used": rag_result.get("tools_used"),
            }
        }
        return JSONResponse(combined_response)
    except Exception as exc:
        logger.exception("Chat endpoint error")
        raise HTTPException(status_code=500, detail=str(exc))


# ===================== UPDATED WEBSOCKET ENDPOINT =====================
@app.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    """
    Unified voice+chat socket.

    Client can:
      1) Send BINARY audio frames
         - 4-byte little-endian header for metadata length, then UTF-8 JSON metadata, then raw PCM16LE
      2) Send TEXT control packets:
         - {"type":"text_query","text":"..."}        -> runs a normal turn with the given text
         - {"type":"context","text":"..."}           -> logs to memory only, sends NOTHING back
         - {"type":"cancel_tts"}                     -> barge-in: cancels current TTS/audio stream (if any)

    Outbound (normal turns only): "text_delta" (stream), "canvas_update", "text_chunk", "assistant_transcript", "turn_end".
    """
    await websocket.accept()
    logger.info("voice_ws.accepted")

    loop = asyncio.get_running_loop()

    # ---- Session guard ----
    session_id = websocket.headers.get("X-Session-Id") or websocket.query_params.get("session_id")
    if not session_id:
        await websocket.close(code=1008)
        return

    assert state.session_store is not None
    session = await state.session_store.get(session_id)
    if not session:
        await websocket.close(code=1008)
        return

    # ---- Per-connection state ----
    messages = [{"role": "system", "content": "CanvasAgent session"}]
    ws_send_lock = asyncio.Lock()
    transcripts_q: asyncio.Queue[str] = asyncio.Queue(maxsize=4)   # user utterances (now from ElevenLabs STT OR text_query)
    events_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)     # VAD/recorder events
    cancel_tts_event = asyncio.Event()                             # UI-only signal to cancel ongoing TTS/audio
    stop_event = asyncio.Event()
    tts_active = asyncio.Event()

    recorder = None
    recorder_ready = threading.Event()
    recorder_stop = threading.Event()

    # audio capture per utterance (paired with transcripts)
    utterance_audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)
    _current_pcm = bytearray()     # accumulates 16kHz PCM16LE for active utterance
    _pcm_lock = asyncio.Lock()
    _current_sample_rate = 16000

    rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]

    def _trim_messages(max_len: int = 40) -> None:
        nonlocal messages
        if len(messages) > max_len:
            del messages[:-max_len]

    # ---------- Worker 1: LLM (+ streaming via _stream_cb) ----------
    async def llm_worker_main():
        logger.info("llm_worker.start")
        current_turn_task: asyncio.Task | None = None

        async def handle_turn(user_text: str, wav_bytes: bytes | None):
            turn_id = uuid.uuid4().hex[:8]
            t0 = time.perf_counter()
            _trim_messages()

            messages.append({"role": "user", "content": user_text})
            _trim_messages()

            token_q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)  # tokens from RAG (text)
            STREAM_END = object()

            ttft_ms: Optional[int] = None
            first_audio_ms: Optional[int] = None
            ttft_trigger = False
            first_audio_trigger = False
            audio_seen = False

            def _stream_cb(evt: Any) -> None:
                nonlocal ttft_ms, ttft_trigger, first_audio_ms, first_audio_trigger, audio_seen
                try:
                    # AUDIO events (text-to-speech stream)
                    if isinstance(evt, dict) and "audio" in evt:
                        audio_seen = True
                        if not first_audio_trigger:
                            first_audio_trigger = True
                            first_audio_ms = int((time.perf_counter() - t0) * 1000)
                            logger.info("metrics.first_audio_ms turn_id=%s first_audio_ms=%d", turn_id, first_audio_ms)
                            tts_active.set()
                        loop.call_soon_threadsafe(
                            asyncio.create_task,
                            send_json_safe(
                                websocket,
                                {"type": "audio_chunk", "data": evt["audio"]},
                                ws_send_lock,
                                logger,
                            )
                        )
                        return

                    # TEXT token events
                    if isinstance(evt, str):
                        if not ttft_trigger:
                            ttft_trigger = True
                            ttft_ms = int((time.perf_counter() - t0) * 1000)
                            logger.info("metrics.ttft_ms turn_id=%s ttft_ms=%d", turn_id, ttft_ms)
                        loop.call_soon_threadsafe(token_q.put_nowait, evt)
                        return
                except Exception as e:
                    logger.warning("stream_cb.error turn_id=%s err=%s", turn_id, e)

            # Run the RAG pipeline (sync in executor)
            rag_future = loop.run_in_executor(None, functools.partial(rag_pipeline.handle, user_text, _stream_cb))

            # chunker consumer: tokens -> text_delta
            chunker = SentenceChunker(min_chunk_words=1, max_chunk_words=11)

            async def chunker_consumer():
                buf = []
                while True:
                    item = await token_q.get()
                    if item is STREAM_END:
                        # flush tail
                        tail = chunker.flush_unterminated().strip()
                        if tail:
                            await send_json_safe(websocket, {"type": "text_delta", "data": tail}, ws_send_lock, logger)
                        return
                    buf.append(item)
                    delta = "".join(buf); buf.clear()
                    for ch in chunker.feed(delta):
                        if ch and ch.strip():
                            ok = await send_json_safe(websocket, {"type": "text_delta", "data": ch.strip()}, ws_send_lock, logger)
                            if not ok:
                                return

            chunk_task = asyncio.create_task(chunker_consumer())

            speak_text = ""
            try:
                await send_json_safe(websocket, {"type": "canvas_update", "data": {"component": "Loading", "props": {}}}, ws_send_lock, logger)

                rag_result = await rag_future

                speak_text = (rag_result.get("answer") or "").strip()
                render_spec = (rag_result.get("canvas_spec") or "")

                component_json = {
                    "component": (render_spec or {}).get("component"),
                    "props": (render_spec or {}).get("props", {})
                }
                if not await send_json_safe(websocket, {"type": "canvas_update", "data": component_json}, ws_send_lock, logger):
                    stop_event.set(); return

                # Final full text once available
                if speak_text:
                    await send_json_safe(websocket, {"type": "text_chunk", "data": speak_text}, ws_send_lock, logger)
                
                if speak_text and not audio_seen:
                    print("SPEAK TEXT IS: ", speak_text)
                    try:
                        # synth in threadpool so we don't block the loop
                        wav_bytes_kokoro = await loop.run_in_executor(
                            None,
                            functools.partial(kokoro_tts_wav_bytes, speak_text, voice="af_kore", lang_code="a")
                        )
                        if wav_bytes_kokoro:
                            tts_active.set()
                            for part in chunk_bytes(wav_bytes_kokoro, sz=48_000):
                                b64 = base64.b64encode(part).decode("ascii")
                                if cancel_tts_event.is_set():
                                    break
                                ok = await send_json_safe(websocket, {"type": "audio_chunk", "data": b64}, ws_send_lock, logger)
                                if not ok:
                                    break
                        else:
                            traceback.print_exc()
                            logger.info("kokoro_tts: unavailable or returned empty audio; skipping fallback")
                    except Exception:
                        logger.exception("kokoro_tts_fallback.failed")

            except Exception:
                logger.exception(f"RAG Pipeline .handle() failed for turn {turn_id}")
                await send_json_safe(websocket, {"type": "error", "data": "rag_pipeline_error"}, ws_send_lock, logger)
            finally:
                with contextlib.suppress(Exception):
                    await token_q.put(STREAM_END)

            with contextlib.suppress(asyncio.CancelledError):
                await chunk_task

            tts_active.clear()

            if speak_text:
                await send_json_safe(websocket, {"type": "assistant_transcript", "data": speak_text}, ws_send_lock, logger)
            await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)

            cancel_tts_event.clear()

            total_ms = int((time.perf_counter() - t0) * 1000)
            if ttft_ms is None: ttft_ms = -1
            if first_audio_ms is None: first_audio_ms = -1
            logger.info("turn_done turn_id=%s total_ms=%d ttft_ms=%d first_audio_ms=%d", turn_id, total_ms, ttft_ms, first_audio_ms)

        # consume transcripts (from STT OR text_query)
        while not stop_event.is_set():
            transcript = await transcripts_q.get()
            if transcript is None:
                break
            transcript = transcript.strip()
            if not transcript:
                continue

            # pair the transcript with its utterance audio (WAV bytes) if any
            wav_bytes = None
            try:
                wav_bytes = await asyncio.wait_for(utterance_audio_q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                logger.warning("utterance_audio_q.timeout; proceeding without audio")

            # barge-in: cancel prior turn if speaking
            if (current_turn_task and not current_turn_task.done()):
                cancel_tts_event.set()
                current_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(current_turn_task, timeout=1.0)

            current_turn_task = asyncio.create_task(handle_turn(transcript, wav_bytes))

        logger.info("llm_worker.stop")

    # ---------- Worker 2: Event sender ----------
    async def event_sender():
        logger.info("event_sender.start")
        while not stop_event.is_set():
            evt = await events_q.get()
            if evt is None:
                break

            etype = evt.get("type")

            # Cancel speaking only when user actually starts recording a new utterance
            if etype == "recording_start":
                if tts_active.is_set():
                    logger.info("barge_in: recording_start -> cancel_tts")
                    cancel_tts_event.set()
                    await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)

                # reset buffer for this utterance
                async with _pcm_lock:
                    _current_pcm.clear()

                # forward event
                await send_json_safe(websocket, evt, ws_send_lock, logger)
                continue

            if etype == "recording_stop":
                # finalize audio, wrap to WAV, enqueue for pairing with transcript
                try:
                    async with _pcm_lock:
                        pcm_bytes = bytes(_current_pcm)
                    if pcm_bytes:
                        wav_bytes = pcm16le_to_wav_bytes(pcm_bytes, sample_rate=_current_sample_rate, channels=1)
                        await utterance_audio_q.put(wav_bytes)
                    else:
                        wav_bytes = b""
                        await utterance_audio_q.put(b"")
                except Exception:
                    logger.exception("utterance_audio.finalize_failed")
                    wav_bytes = b""
                    with contextlib.suppress(Exception):
                        await utterance_audio_q.put(b"")

                # ===== NEW: transcribe with ElevenLabs, then feed your pipeline =====
                try:
                    transcript_text = await eleven_transcribe_wav(wav_bytes) if wav_bytes else ""
                    if transcript_text:
                        await q_put_or_drop(transcripts_q, transcript_text, "transcripts", logger)
                        await q_put_or_drop(events_q, {"type": "fullSentence", "data": transcript_text}, "events", logger)
                    else:
                        logger.info("ElevenLabs STT returned empty transcript.")
                except Exception:
                    logger.exception("elevenlabs_stt.failed")

                # forward event to client
                await send_json_safe(websocket, evt, ws_send_lock, logger)
                continue

            # Forward other events as-is (vad_start/stop, realtime, etc.)
            if not await send_json_safe(websocket, evt, ws_send_lock, logger):
                stop_event.set()
                break

        logger.info("event_sender.stop")

    # ---------- Recorder thread ----------
    def recorder_worker(loop_):
        nonlocal recorder
        try:
            rec = AudioToTextRecorder(
                model="base.en",
                device="cpu",
                realtime_model_type="tiny.en",
                language="en",
                enable_realtime_transcription=False,   # CHANGED: disable live transcription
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
                on_realtime_transcription_update=None,  # CHANGED: no live text
                on_recording_start=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "recording_start"}, "events", logger), loop_),
                on_recording_stop=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "recording_stop"}, "events", logger), loop_),
                on_vad_start=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "vad_start"}, "events", logger), loop_),
                on_vad_stop=lambda: asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "vad_stop"}, "events", logger), loop_),
            )
            recorder = rec
            recorder_ready.set()

            # NOTE: We no longer use rec.text(...) to get final transcripts.
            # It only provides VAD segmentation; final text comes from ElevenLabs in event_sender.

            while not recorder_stop.is_set():
                try:
                    rec.text(lambda _ignored: None)  # keep VAD loop alive
                except Exception as e:
                    logger.error(f"Recorder error: {e}")
                    time.sleep(0.1) # prevent hot-loop
            logger.info("Recorder worker loop exited.")
        finally:
            recorder_ready.set()
            if recorder:
                recorder.shutdown()
                recorder = None
            logger.info("Recorder worker thread finished.")

    # ---------- Main receive loop ----------
    try:
        # start recorder before we accept audio frames
        recorder_thread = threading.Thread(target=recorder_worker, args=(loop,), daemon=True)
        recorder_thread.start()

        if not recorder_ready.wait(timeout=5.0):
            logger.error("Recorder thread failed to start in time.")
            raise Exception("Recorder failed")

        llm_task = asyncio.create_task(llm_worker_main())
        event_task = asyncio.create_task(event_sender())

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
                # --- TEXT control packets (chat over same socket) ---
                if "text" in message and message["text"]:
                    try:
                        payload = json.loads(message["text"])
                    except json.JSONDecodeError:
                        logger.warning("voice_ws.bad_text_json")
                        continue

                    pkt_type = payload.get("type")
                    print(f"Received packet type: {pkt_type}")
                    if pkt_type == "text_query":
                        text = payload.get("text", "")
                        if isinstance(text, str) and text.strip():
                            try:
                                transcripts_q.put_nowait(text.strip())
                            except asyncio.QueueFull:
                                await send_json_safe(websocket, {"type": "error", "data": "busy"}, ws_send_lock, logger)
                                continue
                            # Pair with "no audio" for this turn
                            try:
                                await utterance_audio_q.put(b"")
                            except Exception:
                                pass
                        continue

                    if pkt_type == "context":
                        text = payload.get("text", "")
                        if isinstance(text, str) and text.strip():
                            try:
                                from rag_pipeline.semantic import classify_category_nlp
                                last_cat = rag_pipeline.memory.get_last_user_category()
                                category, conf, metrics = classify_category_nlp(text, rag_pipeline.memory, last_cat)
                                cat_key = rag_pipeline._category_for_memory(category)
                                rag_pipeline.memory.append_user(cat_key, text, None)
                                logger.info(f"[context_only] logged under '{cat_key}': {text!r}")
                            except Exception:
                                logger.exception("context_only append failed")
                        # absolutely NO outbound messages
                        continue

                    if pkt_type == "cancel_tts":
                        cancel_tts_event.set()
                        await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)
                        continue

                    # unknown text control packet -> ignore
                    continue

                # --- BINARY audio frames ---
                if "bytes" not in message or message["bytes"] is None:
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
                    chunk = decode_and_resample(chunk, sample_rate)  # ensure 16k mono PCM16LE
                    _current_sample_rate = 16000
                else:
                    _current_sample_rate = 16000

                if recorder and chunk:
                    try:
                        recorder.feed_audio(chunk, original_sample_rate=16000)
                    except Exception as e:
                        logger.error(f"recorder.feed_audio_error: {e}")

                if chunk:
                    try:
                        async with _pcm_lock:
                            _current_pcm.extend(chunk)
                    except Exception as e:
                        logger.warning(f"pcm_buffer.append_failed: {e}")

    finally:
        # ---- Cleanup ----
        logger.info("Starting websocket cleanup...")
        stop_event.set()
        cancel_tts_event.set()
        for q, sentinel in ((transcripts_q, None), (events_q, None)):
            try:
                q.put_nowait(sentinel)
            except Exception:
                pass

        recorder_stop.set()
        if recorder:
            with contextlib.suppress(Exception):
                recorder.shutdown()
        if 'recorder_thread' in locals() and recorder_thread.is_alive():
            recorder_thread.join(timeout=2.0)

        # cancel background tasks
        all_tasks = [t for t in [locals().get("llm_task"), locals().get("event_task")] if t]
        for t in all_tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*all_tasks, return_exceptions=True)

        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(Exception):
                await websocket.close(code=1000)
        logger.info("voice_ws.cleaned_up")
