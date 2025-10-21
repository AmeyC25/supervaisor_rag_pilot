from __future__ import annotations
import os

import time
import re
import uuid
import json
import base64

import threading
import contextlib
from contextlib import aclosing
from typing import Optional
from huggingface_hub import login
import os, sys, types, importlib.machinery
import asyncio

token = os.getenv("HUGGINGFACE_HUB_TOKEN")
if token:
    login(token=token, add_to_git_credential=True)

from huggingface_hub import hf_hub_download
print("Downloading CSM Model")
print(hf_hub_download('sesame/csm-1b','model.safetensors', token=os.getenv('HUGGINGFACE_HUB_TOKEN')))

import asyncio

import base64
import logging
import threading
import queue as std_queue  # For thread-safe queues
from typing import Optional, List, Dict, Any
import numpy as np
from scipy.signal import resample  # For resampling
# pip install soundfile
from RealtimeSTT import AudioToTextRecorder  # pip install RealtimeSTT

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse
from starlette.websockets import WebSocketState

# ---- RAG pipeline pieces (REMOVED/REPLACED) ----
# We no longer need the RAG index or pipeline for this endpoint
# from rag_pipeline.index import EnhancedVectorIndex
# from rag_pipeline.config import MODEL_EMBED
# from rag_pipeline.knowledge import load_product_docs_from_json
# from enhanced_knowledge_base import create_comprehensive_knowledge_base
# from rag_pipeline.pipeline import EnhancedPipeline
# from rag_pipeline.cache import SemanticCache
# from rag_pipeline.memory import Memory

# ---- NEW: Import CanvasAgent ----
from rag_pipeline.canvas_agent import CanvasAgent, StoreJSON, RenderSpec

# ---- Your app-specific schemas/session store (assumed present) ----
from .schemas import ChatRequest, SessionResponse, HealthResponse
from .session_manager import SessionStore

# ---- Realtime STT and TTS pieces ----
from RealtimeSTT import AudioToTextRecorder  # pip install RealtimeSTT
from tts_stt.chunker import SentenceChunker
from tts_stt.stt import stt_function
# from tts_stt.tts import tts_stream
from tts_stt.utils import CONTEXT_SEGMENTS

import io
import traceback
import torch
import soundfile as sf

from csm_streaming.generator import load_csm_1b, Generator, Segment
from tts_stt.config import DEVICE, SPEAKER, MAX_AUDIO_LENGTH_MS, TEMPERATURE, TOPK

logger = logging.getLogger("voice-server")

# Device fallback at load time
_device = DEVICE if (DEVICE == "cpu" or torch.cuda.is_available()) else "cpu"
if _device != DEVICE:
    logger.warning("TTS: requested device '%s' not available; using '%s'", DEVICE, _device)


tts_generator: Generator = load_csm_1b("cuda")

def _estimate_max_ms(text: str,
                     wpm: int = 170,
                     headroom: float = 1.25,
                     min_ms: int = 1500,
                     max_ms: int = 120_000) -> int:
    n_words = len(re.findall(r"\b[\w']+\b", text))
    if n_words == 0:
        return min_ms
    est = int((n_words / max(wpm, 1)) * 60_000 * headroom)
    return max(min_ms, min(est, max_ms))

async def tts_stream(text: str, segments: list[Segment] | None = None):
    """
    Async generator of WAV bytes.
    - max_audio_length_ms is dynamic based on word count.
    - Skips invalid/tiny/NaN chunks.
    """
    if not text:
        return
    try:
        if _device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        max_ms = _estimate_max_ms(text)
        yielded = 0
        logger.info("TTS: start text_len=%d words=%d max_ms=%d",
                    len(text), len(text.split()), max_ms)

        for chunk in tts_generator.generate_stream(
            text=text,
            speaker=SPEAKER,
            context=segments or [],
            max_audio_length_ms=max_ms,
            temperature=TEMPERATURE,
            topk=TOPK,
        ):
            if not isinstance(chunk, torch.Tensor):
                continue
            if chunk.numel() < 100 or torch.isnan(chunk).any():
                continue

            buf = io.BytesIO()
            try:
                sf.write(
                    buf,
                    chunk.detach().cpu().float().numpy(),
                    tts_generator.sample_rate,
                    format="WAV",
                )
                data = buf.getvalue()
                if len(data) > MIN_WAV_BYTES:
                    yielded += 1
                    logger.debug("TTS: yield chunk bytes=%d", len(data))
                    yield data
                else:
                    logger.warning("TTS: too-small WAV chunk (%d bytes)", len(data))
            finally:
                buf.close()

        if yielded == 0:
            logger.error("TTS: no audio produced for text=%r", text[:120])

    except Exception:
        logger.error("TTS: exception\n%s", traceback.format_exc())
        return
# ------------------------------------------------------------------
# App + logging
# ------------------------------------------------------------------
app = FastAPI(title="Canvas Agent API", version="1.0.0")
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


class AppState:
    # REPLACED: shared_index is no longer needed
    # shared_index: Optional[EnhancedVectorIndex] = None
    
    # NEW: We store the store's JSON data globally
    store_json: Optional[StoreJSON] = None
    session_store: Optional[SessionStore] = None

state = AppState()

# ------------------------------------------------------------------
# System prompt (No longer used by CanvasAgent, but kept for reference)
# ------------------------------------------------------------------
SYSTEM_PROMPT = """You are Store Assistant AI. ...""" # (Original prompt)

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

# ------------------------------------------------------------------
# RAG pipeline bootstrap (REPLACED)
# ------------------------------------------------------------------

# REMOVED: build_shared_index() is no longer needed.

# NEW: Function to load the store JSON
def load_store_json() -> StoreJSON:
    """Loads the product.json data."""
    # Assumes product.json is in the root 'gemini' folder
    root_dir = os.path.dirname(os.path.abspath(__file__))
    product_json_path = os.path.join(root_dir, "..", "product.json")
    
    store_data: StoreJSON = {}
    if os.path.exists(product_json_path):
        logger.info(f"Loading StoreJSON from {product_json_path}")
        try:
            with open(product_json_path, "r") as f:
                store_data = json.load(f)
            logger.info(f"Loaded {len(store_data.get('products', []))} products from JSON.")
        except Exception as e:
            logger.error(f"Failed to load product.json: {e}")
            raise
    else:
        logger.error(f"product.json not found at {product_json_path}")
        raise FileNotFoundError(f"product.json not found at {product_json_path}")
        
    return store_data

# REPLACED: pipeline_factory now creates a CanvasAgent
def pipeline_factory() -> CanvasAgent:
    """Factory to create a new CanvasAgent for a session."""
    assert state.store_json is not None, "Store JSON not initialized"
    
    def on_cache_update(cache: Dict[str, Any]):
        # This callback can be used for logging or persistence
        logger.debug(f"CanvasAgent cache updated: {cache}")
        pass
        
    return CanvasAgent(store_json=state.store_json, on_cache_update=on_cache_update)

@app.on_event("startup")
async def on_startup():
    # REPLACED: Load store JSON instead of building vector index
    state.store_json = load_store_json()
    
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)
    for seg in CONTEXT_SEGMENTS:
        logger.info("context_segment_loaded", extra={"speaker": getattr(seg, "speaker", None), "len": len(seg.audio)})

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
    Modified text endpoint to use CanvasAgent.
    Note: This is non-streaming.
    """
    assert state.session_store is not None
    _require_session(x_session_id)
    session = await state.session_store.get(x_session_id)  # type: ignore[arg-type]
    if not session:
        raise HTTPException(status_code=401, detail="Invalid session")
    try:
        # Use the CanvasAgent's methods
        session.pipeline.add("user", req.query)
        result = await session.pipeline.generate() # This returns RenderSpec
        if result and result.get("speak"):
            session.pipeline.add("assistant", result["speak"])
            
        return JSONResponse(result or {"error": "agent failed to generate response"})
    except Exception as exc:
        logger.exception("Chat endpoint error")
        raise HTTPException(status_code=500, detail=str(exc))

# ------------------------------------------------------------------
# Simple debug TTS endpoint
# ------------------------------------------------------------------
@app.get("/debug/tts")
async def debug_tts(text: str = "Hello from TTS"):
    async for b in tts_stream(text, segments=CONTEXT_SEGMENTS):
        if _valid_wav(b):
            return StreamingResponse(io.BytesIO(b), media_type="audio/wav")
    return PlainTextResponse("No audio produced", status_code=500)

# ------------------------------------------------------------------
# WS: /ws/chat (text streaming) - THIS WILL NO LONGER WORK
# ------------------------------------------------------------------
@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    # This endpoint is designed for the RAG pipeline's streaming callback,
    # which the CanvasAgent does not use.
    await websocket.accept()
    await websocket.send_json({
        "type": "error", 
        "data": "This text streaming endpoint is not supported by the CanvasAgent. Use /ws/voice."
    })
    await websocket.close(code=1008)
    return


@app.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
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
    # 'messages' list is only for local trimming, agent has its own history
    messages = [{"role": "system", "content": "CanvasAgent session"}]
    ws_send_lock = asyncio.Lock()
    transcripts_q: asyncio.Queue[str] = asyncio.Queue(maxsize=4)   # user utterances
    events_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)     # VAD/recorder events
    cancel_tts_event = asyncio.Event()                             # cancel ongoing TTS
    stop_event = asyncio.Event()                                   # connection teardown
    tts_active = asyncio.Event()                                   # true while we are streaming TTS

    recorder = None
    recorder_ready = threading.Event()
    recorder_stop = threading.Event()

    def _trim_messages(max_len: int = 40) -> None:
        nonlocal messages
        if len(messages) > max_len:
            del messages[:-max_len]

    # ---------- Worker 1: LLM + TTS (HEAVILY MODIFIED) ----------
    async def llm_worker_main():
        logger.info("llm_worker.start")
        current_turn_task: asyncio.Task | None = None

        async def handle_turn(transcript: str):
            turn_id = uuid.uuid4().hex[:8]
            t0 = time.perf_counter()
            _trim_messages() # Manages local 'messages' list

            # echo user's transcript
            if not await send_json_safe(websocket, {"type": "user_transcript", "data": transcript}, ws_send_lock, logger):
                stop_event.set(); return

            # --- START OF MODIFICATION: Replaced RAG streaming ---
            
            # 1. Add user message to agent's internal history
            # 'session.pipeline' is our CanvasAgent instance
            session.pipeline.add("user", transcript)
            
            # 2. Call the CanvasAgent's generate method
            # This is a single, non-streaming async call
            render_spec: Optional[RenderSpec] = None
            try:
                render_spec = await session.pipeline.generate()
                if not render_spec:
                    raise Exception("No render spec returned from agent")
            except Exception as e:
                logger.exception(f"CanvasAgent.generate() failed for turn {turn_id}")
                await send_json_safe(websocket, {"type": "error", "data": "internal_error"}, ws_send_lock, logger)
                return # End turn

            # 3. Extract speak text and UI component JSON
            speak_text = (render_spec.get("speak") or "").strip()
            component_json = {
                "component": render_spec.get("component"),
                "props": render_spec.get("props", {})
            }
            
            # 4. Send the new UI component spec to the client
            #    This is a NEW websocket message type you must handle on your frontend
            if not await send_json_safe(websocket, {"type": "canvas_update", "data": component_json}, ws_send_lock, logger):
                stop_event.set(); return

            # 5. Add assistant's "speak" text to agent's internal history
            if speak_text:
                session.pipeline.add("assistant", speak_text)
            
            # --- END OF MODIFICATION ---

            # The rest of the function streams TTS from 'speak_text'
            chunker = SentenceChunker()
            
            # Send full text as "text_chunk" (since we don't stream text anymore)
            if speak_text:
                if not await send_json_safe(websocket, {"type": "text_chunk", "data": speak_text}, ws_send_lock, logger):
                    stop_event.set(); return

            # 6. Stream TTS based on speak_text
            if not speak_text:
                logger.info("turn_done (no speak text)", extra={"turn_id": turn_id})
                tts_active.clear()
            
            try:
                # Feed the whole speak_text to the chunker
                for sentence in chunker.feed(speak_text):
                    if cancel_tts_event.is_set() or stop_event.is_set():
                        break
                    try:
                        tts_active.set()
                        audio_chunks = 0
                        async with aclosing(tts_stream(sentence, segments=CONTEXT_SEGMENTS)) as gen:
                            async for audio_bytes in gen:
                                if cancel_tts_event.is_set() or stop_event.is_set():
                                    break
                                if not audio_bytes or len(audio_bytes) <= MIN_WAV_BYTES:
                                    continue  # skip invalid/tiny WAVs
                                ok = await send_json_safe(
                                    websocket,
                                    {"type": "audio_chunk", "data": base64.b64encode(audio_bytes).decode("utf-8")},
                                    ws_send_lock, logger
                                )
                                if not ok:
                                    stop_event.set(); break
                                audio_chunks += 1
                        logger.info("TTS: sentence_done chunks_sent=%d", audio_chunks)
                    except Exception:
                        logger.exception("tts_stream_error")
                    finally:
                        tts_active.clear()

                # flush tail (optional)
                if not cancel_tts_event.is_set() and not stop_event.is_set():
                    tail = chunker.flush_unterminated()
                    if tail:
                        try:
                            tts_active.set()
                            audio_chunks = 0
                            async with aclosing(tts_stream(tail, segments=CONTEXT_SEGMENTS)) as gen:
                                async for audio_bytes in gen:
                                    if cancel_tts_event.is_set() or stop_event.is_set():
                                        break
                                    if not audio_bytes or len(audio_bytes) <= MIN_WAV_BYTES:
                                        continue
                                    ok = await send_json_safe(
                                        websocket,
                                        {"type": "audio_chunk", "data": base64.b64encode(audio_bytes).decode("utf-8")},
                                        ws_send_lock, logger
                                    )
                                    if not ok:
                                        stop_event.set(); break
                                    audio_chunks += 1
                            logger.info("TTS: tail_done chunks_sent=%d", audio_chunks)
                        except Exception:
                            logger.exception("tts_stream_tail_error")
                        finally:
                            tts_active.clear()

                final_text = speak_text
                await send_json_safe(websocket, {"type": "assistant_transcript", "data": final_text}, ws_send_lock, logger)
                await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)
                messages.append({"role": "user", "content": transcript})
                messages.append({"role": "assistant", "content": final_text})
                _trim_messages()

            except Exception:
                logger.exception("handle_turn_error")
            finally:
                cancel_tts_event.clear()
                logger.info("turn_done", extra={"turn_id": turn_id, "latency_ms": int((time.perf_counter()-t0)*1000)})

        # consume transcripts
        while not stop_event.is_set():
            transcript = await transcripts_q.get()
            if transcript is None:
                break
            transcript = transcript.strip()
            if not transcript:
                continue

            # barge-in: cancel prior turn if speaking
            if current_turn_task and not current_turn_task.done():
                cancel_tts_event.set()
                current_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(current_turn_task, timeout=1.0)

            current_turn_task = asyncio.create_task(handle_turn(transcript))

        logger.info("llm_worker.stop")

    # ---------- Worker 2: Event sender (ONLY cancels on real recording) ----------
    async def event_sender():
        logger.info("event_sender.start")
        while not stop_event.is_set():
            evt = await events_q.get()
            if evt is None:
                break

            etype = evt.get("type")

            # Cancel TTS only when user actually starts recording a new utterance
            if etype == "recording_start":
                if tts_active.is_set():
                    logger.info("barge_in: recording_start -> cancel_tts")
                    cancel_tts_event.set()
                    await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)
                # forward event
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

            def full_sentence_callback(text: str):
                asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(transcripts_q, text, "transcripts", logger), loop_)
                asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, {"type": "fullSentence", "data": text}, "events", logger), loop_)

            while not recorder_stop.is_set():
                try:
                    rec.text(full_sentence_callback)
                except Exception as e:
                    logger.error(f"Recorder error: {e}")
                    time.sleep(0.1) # prevent hot-loop
                    # break # Option to stop the thread on error
            logger.info("Recorder worker loop exited.")
        finally:
            recorder_ready.set()
            if recorder:
                recorder.shutdown()
                recorder = None
            logger.info("Recorder worker thread finished.")


    recorder_thread = threading.Thread(target=recorder_worker, args=(loop,), daemon=True)
    recorder_thread.start()

    # ---------- Main receive loop ----------
    try:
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
                    chunk = decode_and_resample(chunk, sample_rate)

                if recorder and chunk:
                    try:
                        recorder.feed_audio(chunk, original_sample_rate=16000)
                    except Exception as e:
                        logger.error(f"recorder.feed_audio_error: {e}")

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
        if recorder_thread.is_alive():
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