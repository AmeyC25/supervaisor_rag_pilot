from __future__ import annotations
import os

import time
import re
import uuid
import json
import base64
import functools # NEW: For running sync code in executor

import threading
import contextlib
from contextlib import aclosing
from typing import Optional, List, Dict, Any, TypedDict # NEW: Added TypedDict
from huggingface_hub import login
import os, sys, types, importlib.machinery
import asyncio

token = os.getenv("HUGGINGFACE_HUB_TOKEN")
if token:
    login(token=token, add_to_git_credential=True)
from dotenv import load_dotenv

load_dotenv()

# from huggingface_hub import hf_hub_download
# print("Downloading CSM Model")

# print(hf_hub_download('sesame/csm-1b','model.safetensors', token=os.getenv('HUGGINGFACE_HUB_TOKEN')))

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

# ---- RAG pipeline pieces (NOW USED) ----
from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.config import MODEL_EMBED
from rag_pipeline.knowledge import load_product_docs_from_json
from enhanced_knowledge_base import create_comprehensive_knowledge_base
from rag_pipeline.pipeline import EnhancedPipeline
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory

# ---- NEW: Import CanvasAgent ----
# from rag_pipeline.canvas_agent import CanvasAgent, StoreJSON, RenderSpec

# ---- Your app-specific schemas/session store (assumed present) ----
from .schemas import ChatRequest, SessionResponse, HealthResponse
from .session_manager import SessionStore

# ---- Realtime STT and TTS pieces ----
from RealtimeSTT import AudioToTextRecorder  # pip install RealtimeSTT
from tts_stt.chunker import SentenceChunker
from tts_stt.stt import stt_function
from tts_stt.transcript_fixing import fix_transcript, fix_transcript_audio
# from tts_stt.tts import tts_stream
# from tts_stt.utils import CONTEXT_SEGMENTS

import io
import traceback
import torch
import soundfile as sf

# from csm_streaming.generator import load_csm_1b, Generator, Segment
from tts_stt.config import DEVICE, SPEAKER, MAX_AUDIO_LENGTH_MS, TEMPERATURE, TOPK

logger = logging.getLogger("voice-server")

# Device fallback at load time
_device = DEVICE if (DEVICE == "cpu" or torch.cuda.is_available()) else "cpu"
if _device != DEVICE:
    logger.warning("TTS: requested device '%s' not available; using '%s'", DEVICE, _device)


# tts_generator: Generator = load_csm_1b("cuda")


StoreJSON = Dict[str, Any]

# Tunables for streaming behavior
_PACKET_MS = 600         # target duration per emitted WAV yield (~0.6s)
_MIN_PACKET_MS = 300     # never emit smaller than this unless flushing tail
_MAX_PACKET_MS = 1200    # allow bigger packets to reduce yield churn under bursty model chunks
_FADE_MS = 0             # 0 = off; set small (e.g. 3–5) only if you ever hear clicks
_USE_EMA_LEVELING = True # stabilize loudness a bit between yields
_EMA_ALPHA = 0.15        # 0..1; lower = smoother/slower changes
_TARGET_RMS = 0.05       # ~ -26 dBFS target energy (tweak to taste)
_EPS = 1e-8

def _apply_optional_fades(x: np.ndarray, sr: int, fade_ms: int) -> None:
    """In-place very short fade-in/out to reduce clicks (disabled by default)."""
    if fade_ms <= 0:
        return
    n = int(sr * fade_ms / 1000)
    if n < 2 or x.size < 2*n:
        return
    # linear ramps
    ramp_in  = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
    ramp_out = ramp_in[::-1]
    x[:n]  *= ramp_in
    x[-n:] *= ramp_out


def _estimate_max_ms(text: str,
                     wpm: int = 170,
                     headroom: float = 1.65,
                     min_ms: int = 1500,
                     max_ms: int = 120_000) -> int:
    n_words = len(re.findall(r"\b[\w']+\b", text))
    if n_words == 0:
        return min_ms
    est = int((n_words / max(wpm, 1)) * 60_000 * headroom)
    return max(min_ms, min(est, max_ms))


def _ema_level(current: float, prev: float | None) -> float:
    if prev is None:
        return current
    return _EMA_ALPHA * current + (1.0 - _EMA_ALPHA) * prev

# async def tts_stream(text: str, segments: list[Segment] | None = None):
#     """
#     Async generator of WAV bytes.
#     - Groups multiple model frames into ~600ms packets → far fewer mini-WAVs.
#     - Keeps context stable. Uses dynamic-but-bounded max length.
#     - Skips invalid/tiny/NaN chunks.
#     - Optional EMA RMS leveling for consistent perceived loudness.
#     """
#     if not text:
#         return
#     try:
#         if _device == "cuda" and torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()

#         # 1) Conditioning & duration
#         context = segments if segments is not None else CONTEXT_SEGMENTS
#         max_ms = _estimate_max_ms(text)
#         # sensible bounds
#         if max_ms < 1500:   max_ms = 1500
#         if max_ms > 120_000: max_ms = 120_000

#         sr = tts_generator.sample_rate
#         target_packet = int(sr * _PACKET_MS / 1000)
#         min_packet    = int(sr * _MIN_PACKET_MS / 1000)
#         max_packet    = int(sr * _MAX_PACKET_MS / 1000)

#         logger.info("TTS: start text_len=%d words=%d max_ms=%d packet_ms~%d",
#                     len(text), len(text.split()), max_ms, _PACKET_MS)

#         # 2) Accumulate model chunks, emit as larger WAV packets
#         buf = []             # list[np.ndarray float32]
#         buf_samples = 0
#         yielded = 0
#         ema_rms: float | None = None

#         def _emit_packet(arr: np.ndarray):
#             nonlocal yielded, ema_rms
#             if arr.size == 0:
#                 return None
#             # Optional EMA leveling (light touch)
#             if _USE_EMA_LEVELING:
#                 rms = float(np.sqrt(np.mean(np.square(arr), dtype=np.float32)) + _EPS)
#                 ema_rms = _ema_level(rms, ema_rms)
#                 # bring EMA RMS toward target gently
#                 if ema_rms > _EPS:
#                     gain = _TARGET_RMS / ema_rms
#                     # clamp gain to avoid pumping
#                     gain = float(np.clip(gain, 0.5, 2.0))
#                     arr = np.clip(arr * gain, -1.0, 1.0)

#             # Optional micro fades (disabled by default)
#             if _FADE_MS > 0:
#                 _apply_optional_fades(arr, sr, _FADE_MS)

#             # Encode one WAV
#             mem = io.BytesIO()
#             sf.write(mem, arr.astype(np.float32), sr, format="WAV")
#             data = mem.getvalue()
#             mem.close()

#             if len(data) > MIN_WAV_BYTES:
#                 yielded += 1
#                 logger.debug("TTS: yield packet bytes=%d samples=%d", len(data), arr.size)
#                 return data
#             else:
#                 logger.warning("TTS: too-small WAV packet (%d bytes)", len(data))
#                 return None

#         # 3) Stream from model
#         for chunk in tts_generator.generate_stream(
#             text=text,
#             speaker=SPEAKER,
#             context=context,
#             max_audio_length_ms=max_ms,
#             temperature=TEMPERATURE,
#             topk=TOPK,
#         ):
#             if not isinstance(chunk, torch.Tensor):
#                 continue
#             if chunk.numel() < 100 or torch.isnan(chunk).any():
#                 continue

#             x = chunk.detach().cpu().float().numpy()  # [-1,1] float32 mono
#             buf.append(x)
#             buf_samples += x.shape[0]

#             # Emit when we’ve got enough for a smooth packet
#             if buf_samples >= target_packet or buf_samples >= max_packet:
#                 # concatenate and (optionally) split remainder if excessively long
#                 packet = np.concatenate(buf, dtype=np.float32) if len(buf) > 1 else buf[0]
#                 buf.clear()
#                 buf_samples = 0

#                 # If the packet got too big, sub-slice into ~target_packet sized parts
#                 start = 0
#                 plen = packet.shape[0]
#                 while plen - start > 0:
#                     take = min(target_packet, plen - start)
#                     # avoid ultra tiny emits (unless it's last piece)
#                     if take < min_packet and (plen - start) > min_packet:
#                         take = min_packet
#                     sub = packet[start:start+take].copy()
#                     start += take
#                     wav_bytes = _emit_packet(sub)
#                     if wav_bytes is not None:
#                         yield wav_bytes

#         # 4) Flush tail
#         if buf_samples > 0:
#             packet = np.concatenate(buf, dtype=np.float32) if len(buf) > 1 else buf[0]
#             buf.clear()
#             sub = packet.copy()
#             wav_bytes = _emit_packet(sub)
#             if wav_bytes is not None:
#                 yield wav_bytes

#         if yielded == 0:
#             logger.error("TTS: no audio produced for text=%r", text[:120])

#     except Exception:
#         logger.error("TTS: exception\n%s", traceback.format_exc())
#         return




# async def tts_stream(text: str, segments: list[Segment] | None = None):
#     """
#     Async generator of WAV bytes (ONE SHOT).
#     - Keeps your EMA RMS leveling and optional fades.
#     - Writes directly into a single in-memory WAV and yields once at the end.
#     - Same signature as tts_stream (different name to avoid breaking callers).
#     """
#     if not text:
#         return
#     try:
#         print('NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN')
#         print(text)
#         print('NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN')
#         if _device == "cuda" and torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()

#         # 1) Conditioning & duration (same bounds)
#         context = segments if segments is not None else CONTEXT_SEGMENTS
#         max_ms = _estimate_max_ms(text)
#         if max_ms < 1500:    max_ms = 1500
#         if max_ms > 120_000: max_ms = 120_000

#         sr = tts_generator.sample_rate
#         logger.info(
#             "TTS(full): start text_len=%d words=%d max_ms=%d",
#             len(text), len(text.split()), max_ms
#         )

#         # 2) Prepare in-memory WAV writer (constant memory)
#         buf = io.BytesIO()
#         wrote_any = False
#         ema_rms: float | None = None

#         with sf.SoundFile(buf, mode="w", samplerate=sr, channels=1, format="WAV", subtype="PCM_16") as wf:
#             # 3) Consume model stream completely
#             for chunk in tts_generator.generate_stream(
#                 text=text,
#                 speaker=SPEAKER,
#                 context=context,
#                 max_audio_length_ms=max_ms,
#                 temperature=TEMPERATURE,
#                 topk=TOPK,
#             ):
#                 if not isinstance(chunk, torch.Tensor):
#                     continue
#                 if chunk.numel() < 10 or torch.isnan(chunk).any():
#                     continue

#                 # float32 mono in [-1, 1]
#                 x = chunk.detach().cpu().float().numpy()

#                 # --- keep your EMA leveling exactly the same semantics ---
#                 if _USE_EMA_LEVELING:
#                     rms = float(np.sqrt(np.mean(np.square(x), dtype=np.float32)) + _EPS)
#                     ema_rms = _ema_level(rms, ema_rms)
#                     if ema_rms > _EPS:
#                         gain = _TARGET_RMS / ema_rms
#                         gain = float(np.clip(gain, 0.5, 2.0))  # clamp
#                         x = np.clip(x * gain, -1.0, 1.0)

#                 if _FADE_MS > 0:
#                     _apply_optional_fades(x, sr, _FADE_MS)

#                 # write straight into the one WAV file
#                 wf.write(x)
#                 wrote_any = True

#         if not wrote_any:
#             logger.error("TTS(full): no audio produced for text=%r", text[:120])
#             return

#         data = buf.getvalue()
#         buf.close()

#         if len(data) > MIN_WAV_BYTES:
#             logger.debug("TTS(full): yield one packet bytes=%d", len(data))
#             yield data
#         else:
#             logger.warning("TTS(full): final WAV too small (%d bytes)", len(data))

#     except Exception:
#         logger.error("TTS(full): exception\n%s", traceback.format_exc())
#         return



import io, wave
import numpy as np


MIN_WAV_BYTES = 6 # keep your constant
##########
# async def tts_stream(text: str, segments: list[Segment] | None = None):
#     if not text:
#         return
#     try:
#         if _device == "cuda" and torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()

#         context = segments if segments is not None else CONTEXT_SEGMENTS
#         max_ms = _estimate_max_ms(text)
#         max_ms = max(1500, min(max_ms, 120_000))

#         sr = tts_generator.sample_rate
#         frames = []  # list[np.ndarray float32]

#         for chunk in tts_generator.generate_stream(
#             text=text,
#             speaker=SPEAKER,
#             context=context,
#             max_audio_length_ms=max_ms,
#             temperature=TEMPERATURE,
#             topk=TOPK,
#         ):
#             if not isinstance(chunk, torch.Tensor):
#                 continue
#             # accept even tiny final chunks; just ignore NaNs safely
#             x = torch.nan_to_num(chunk).detach().cpu().float().numpy()
#             if x.size == 0:
#                 continue
#             frames.append(x)

#         if not frames:
#             logger.error("TTS(A): no audio produced")
#             return

#         audio = np.concatenate(frames, dtype=np.float32)
#         # Convert to int16 without normalization (scale [-1,1] to int16 range)
#         audio_i16 = np.clip(audio, -1.0, 1.0)
#         audio_i16 = (audio_i16 * 32767.0).astype(np.int16)

#         buf = io.BytesIO()
#         with wave.open(buf, "wb") as w:
#             w.setnchannels(1)
#             w.setsampwidth(2)       # 16-bit
#             w.setframerate(sr)
#             w.writeframes(audio_i16.tobytes())
#         data = buf.getvalue()
#         buf.close()

#         if len(data) > MIN_WAV_BYTES:
#             yield data
#         else:
#             logger.warning("TTS(A): WAV too small (%d bytes)", len(data))

#     except Exception:
#         logger.error("TTS(A): exception\n%s", traceback.format_exc())
#         return
##########



# async def tts_stream(text: str, segments: list[Segment] | None = None):
#     """
#     Async generator of WAV bytes.
#     - max_audio_length_ms is dynamic based on word count.
#     - Skips invalid/tiny/NaN chunks.
#     """
#     if not text:
#         return
#     try:
#         if _device == "cuda" and torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()

#         max_ms = _estimate_max_ms(text)
#         yielded = 0
#         logger.info("TTS: start text_len=%d words=%d max_ms=%d",
#                     len(text), len(text.split()), max_ms)

#         for chunk in tts_generator.generate_stream(
#             text=text,
#             speaker=SPEAKER,
#             context=segments or [],
#             max_audio_length_ms=max_ms,
#             temperature=TEMPERATURE,
#             topk=TOPK,
#         ):
#             if not isinstance(chunk, torch.Tensor):
#                 continue
#             if chunk.numel() < 100 or torch.isnan(chunk).any():
#                 continue
            

#             buf = io.BytesIO()
#             try:
#                 sf.write(
#                     buf,
#                     chunk.detach().cpu().float().numpy(),
#                     tts_generator.sample_rate,
#                     format="WAV",
#                 )
#                 data = buf.getvalue()
#                 if len(data) > MIN_WAV_BYTES:
#                     yielded += 1
#                     logger.debug("TTS: yield chunk bytes=%d", len(data))
#                     yield data
#                 else:
#                     logger.warning("TTS: too-small WAV chunk (%d bytes)", len(data))
#             finally:
#                 buf.close()

#         if yielded == 0:
#             logger.error("TTS: no audio produced for text=%r", text[:120])

#     except Exception:
#         logger.error("TTS: exception\n%s", traceback.format_exc())
#         return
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
    # NEW: We store the shared RAG index globally
    shared_index: Optional[EnhancedVectorIndex] = None
    
    # We store the store's JSON data globally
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
    # Assumes product.json is in the root 'gemini' folder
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
    
    # 1. Create RAG pipeline components
    rag_cache = SemanticCache()
    rag_memory = Memory()
    rag_pipeline = EnhancedPipeline(state.shared_index, rag_cache, rag_memory)
    
    # 2. Create CanvasAgent
    # def on_cache_update(cache: Dict[str, Any]):
    #     # This callback can be used for logging or persistence
    #     logger.debug(f"CanvasAgent cache updated: {cache}")
    #     pass
        
    # canvas_agent = CanvasAgent(store_json=state.store_json, on_cache_update=on_cache_update)
    
    # 3. Return both in a dictionary
    return {"rag_pipeline": rag_pipeline}


@app.on_event("startup")
async def on_startup():
    # NEW: Load RAG index
    state.shared_index = build_shared_index()
    
    # Load store JSON for CanvasAgent
    state.store_json = load_store_json()
    
    # Session store will now create sessions with BOTH pipelines
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)
    
    # for seg in CONTEXT_SEGMENTS:
    #     logger.info("context_segment_loaded", extra={"speaker": getattr(seg, "speaker", None), "len": len(seg.audio)})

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
        # session.pipeline is now a SessionPipelines (dict)
        rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]
        # canvas_agent: CanvasAgent = session.pipeline["canvas_agent"]

        # 1. Get RAG response (speech)
        # Note: .handle() is sync, run in thread
        loop = asyncio.get_running_loop()
        rag_result = await loop.run_in_executor(
            None, functools.partial(rag_pipeline.handle, req.query)
        )
        speak_text = (rag_result.get("answer", "")).strip()
        canvas_spec_pipeline = (rag_result.get("canvas_spec", ""))

        
        # 2. Update CanvasAgent with the full turn
        # canvas_agent.add("user", req.query)
        # if speak_text:
        #     canvas_agent.add("assistant", speak_text)
        
        # 3. Get CanvasAgent response (UI)
        # canvas_spec = await canvas_agent.generate() # This returns RenderSpec

        # 4. Combine results for the text response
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

# ------------------------------------------------------------------
# Simple debug TTS endpoint
# ------------------------------------------------------------------
# @app.get("/debug/tts")
# async def debug_tts(text: str = "Hello from TTS"):
#     async for b in tts_stream(text, segments=CONTEXT_SEGMENTS):
#         if _valid_wav(b):
#             return StreamingResponse(io.BytesIO(b), media_type="audio/wav")
#     return PlainTextResponse("No audio produced", status_code=500)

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
    
# --- NEW imports needed for WAV wrapping ---
import io, wave

# (keep all your existing imports as-is above/below)


# --- NEW helper: wrap PCM16LE into WAV bytes ---
def pcm16le_to_wav_bytes(pcm: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw PCM16LE into a minimal WAV container (mono)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)          # 16-bit samples
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


# ===================== UPDATED WEBSOCKET ENDPOINT =====================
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
    messages = [{"role": "system", "content": "CanvasAgent session"}]
    ws_send_lock = asyncio.Lock()
    transcripts_q: asyncio.Queue[str] = asyncio.Queue(maxsize=4)   # user utterances
    events_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)     # VAD/recorder events
    cancel_tts_event = asyncio.Event()                             # now: cancel OpenAI audio stream (UI-only signal)
    stop_event = asyncio.Event()                                   # connection teardown
    tts_active = asyncio.Event()                                   # kept for barge-in semantics

    recorder = None
    recorder_ready = threading.Event()
    recorder_stop = threading.Event()

    # --- NEW: audio capture for each utterance (paired with transcripts) ---
    utterance_audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)
    _current_pcm = bytearray()       # accumulates 16 kHz PCM16LE for active utterance
    _pcm_lock = asyncio.Lock()
    _current_sample_rate = 16000

    def _trim_messages(max_len: int = 40) -> None:
        nonlocal messages
        if len(messages) > max_len:
            del messages[:-max_len]

    # ---------- Worker 1: LLM (+ OpenAI audio via _stream_cb) ----------
    async def llm_worker_main():
        logger.info("llm_worker.start")
        current_turn_task: asyncio.Task | None = None

        async def handle_turn(transcript: str, wav_bytes: bytes | None):
            turn_id = uuid.uuid4().hex[:8]
            t0 = time.perf_counter()
            _trim_messages()

            # transcript misinterpretation and other fixing layer
            logging.info("fix_transcript turn_id=%s transcript=%s", turn_id, transcript)
            transcript_fixing_t = time.perf_counter()

            # --- CHANGED: use audio-based fixer when we have audio bytes ---
            try:
                if wav_bytes:
                    logger.info("fix_transcript_audio.turn_id=%s", turn_id)
                    transcript = fix_transcript_audio(
                        transcript=transcript,
                        audio=wav_bytes,                # << pass bytes
                        force_english=True,             # keep if you want English-only replies
                    )
                else:
                    logger.info("fix_transcript_text.turn_id=%s", turn_id)
                    transcript = fix_transcript(transcript)
            except Exception:
                
                logger.exception("fix_transcript_audio.failed; falling back to raw transcript")

            transcript_fixing_ms = int((time.perf_counter() - transcript_fixing_t) * 1000)
            logger.info("metrics.transcript_fixing_ms turn_id=%s transcript_fixing_ms=%d", turn_id, transcript_fixing_ms)
            logging.info("fixed transcript turn_id=%s transcript=%s", turn_id, transcript)

            # Echo user's transcript
            if not await send_json_safe(websocket, {"type": "user_transcript", "data": transcript}, ws_send_lock, logger):
                stop_event.set(); return

            # Pipelines
            rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]
            # canvas_agent: CanvasAgent = session.pipeline["canvas_agent"]

            # -------- streaming queues --------
            token_q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)  # tokens from RAG (text)
            STREAM_END = object()

            # ---- per-turn metrics
            ttft_ms: Optional[int] = None
            first_audio_ms: Optional[int] = None
            ttft_trigger = False
            first_audio_trigger = False

            # -------- Canvas (user-only) in parallel, emit ASAP --------
            t_canvas = time.perf_counter()
            # canvas_agent.add("user", transcript)
            # ui_task = asyncio.create_task(canvas_agent.generate())
            # try:
            #     render_spec = await ui_task
            # except Exception:
            #     logger.exception(f"CanvasAgent.generate() failed for turn {turn_id}")
            #     render_spec = None
            #     await send_json_safe(websocket, {"type": "error", "data": "canvas_agent_error"}, ws_send_lock, logger)

            # Local message list (no assistant text added here)
            messages.append({"role": "user", "content": transcript})
            _trim_messages()

            # -------- start RAG with stream_callback -> token_q / audio to WS --------
            def _stream_cb(evt: Any) -> None:
                nonlocal ttft_ms, ttft_trigger, first_audio_ms, first_audio_trigger
                try:
                    # AUDIO events: {"audio": "<base64>"}
                    if isinstance(evt, dict) and "audio" in evt:
                        if not first_audio_trigger:
                            first_audio_trigger = True
                            first_audio_ms = int((time.perf_counter() - t0) * 1000)
                            first_audio_ms = int((time.perf_counter() - t0) * 1000)
                            logger.info("metrics.first_audio_ms turn_id=%s first_audio_ms=%d", turn_id, first_audio_ms)
                            tts_active.set()  # we are "speaking"
                        # forward audio chunk to client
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

                    # TEXT events: str tokens
                    if isinstance(evt, str):
                        if not ttft_trigger:
                            ttft_trigger = True
                            ttft_ms = int((time.perf_counter() - t0) * 1000)
                            logger.info("metrics.ttft_ms turn_id=%s ttft_ms=%d", turn_id, ttft_ms)
                        loop.call_soon_threadsafe(token_q.put_nowait, evt)
                        return

                    # ignore anything else
                except Exception as e:
                    logger.warning("stream_cb.error turn_id=%s err=%s", turn_id, e)

            # Run the RAG pipeline (synchronous in executor)
            rag_future = loop.run_in_executor(None, functools.partial(rag_pipeline.handle, transcript, _stream_cb))

            # -------- chunker consumer: tokens -> (optional) text_delta to WS --------
            chunker = SentenceChunker(min_chunk_words=1, max_chunk_words=11)

            async def chunker_consumer():
                buf = []
                while True:
                    item = await token_q.get()
                    if item is STREAM_END:
                        # flush tail (text-only)
                        tail = chunker.flush_unterminated().strip()
                        if tail:
                            await send_json_safe(websocket, {"type": "text_delta", "data": tail}, ws_send_lock, logger)
                        return
                    buf.append(item)
                    delta = "".join(buf)
                    buf.clear()
                    chunks = chunker.feed(delta)
                    for ch in chunks:
                        if ch and ch.strip():
                            # stream interim text deltas to client (optional)
                            ok = await send_json_safe(websocket, {"type": "text_delta", "data": ch.strip()}, ws_send_lock, logger)
                            if not ok:
                                return

            # -------- run consumer, wait for RAG completion --------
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

                # Also send final full text once available
                if speak_text:
                    await send_json_safe(websocket, {"type": "text_chunk", "data": speak_text}, ws_send_lock, logger)
            except Exception:
                logger.exception(f"RAG Pipeline .handle() failed for turn {turn_id}")
                await send_json_safe(websocket, {"type": "error", "data": "rag_pipeline_error"}, ws_send_lock, logger)
            finally:
                # signal end of token stream
                with contextlib.suppress(Exception):
                    await token_q.put(STREAM_END)

            # drain streaming pipeline
            with contextlib.suppress(asyncio.CancelledError):
                await chunk_task

            # mark speaking done if we streamed audio
            tts_active.clear()

            # Final transcript + turn_end
            if speak_text:
                logger.info("metrics.speak_text turn_id=%s speak_text=%s", turn_id, speak_text)
                await send_json_safe(websocket, {"type": "assistant_transcript", "data": speak_text}, ws_send_lock, logger)
            await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)

            cancel_tts_event.clear()

            total_ms = int((time.perf_counter() - t0) * 1000)
            if ttft_ms is None:
                ttft_ms = -1
            if first_audio_ms is None:
                first_audio_ms = -1

            logger.info(
                "turn_done turn_id=%s total_ms=%d ttft_ms=%d first_audio_ms=%d",
                turn_id, total_ms, ttft_ms, first_audio_ms
            )

        # consume transcripts
        while not stop_event.is_set():
            transcript = await transcripts_q.get()
            if transcript is None:
                break
            transcript = transcript.strip()
            if not transcript:
                continue

            # --- NEW: pair the transcript with its utterance audio (WAV bytes) ---
            wav_bytes = None
            try:
                wav_bytes = await asyncio.wait_for(utterance_audio_q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                logger.warning("utterance_audio_q.timeout; proceeding without audio")

            # barge-in: cancel prior turn if speaking
            if current_turn_task and not current_turn_task.done():
                cancel_tts_event.set()
                current_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(current_turn_task, timeout=1.0)

            current_turn_task = asyncio.create_task(handle_turn(transcript, wav_bytes))

        logger.info("llm_worker.stop")

    # ---------- Worker 2: Event sender (ONLY cancels on real recording) ----------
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

                # --- NEW: reset buffer for this utterance ---
                async with _pcm_lock:
                    _current_pcm.clear()

                # forward event
                await send_json_safe(websocket, evt, ws_send_lock, logger)
                continue

            if etype == "recording_stop":
                # --- NEW: finalize audio, wrap to WAV, enqueue for pairing with transcript ---
                try:
                    async with _pcm_lock:
                        pcm_bytes = bytes(_current_pcm)
                    if pcm_bytes:
                        wav_bytes = pcm16le_to_wav_bytes(pcm_bytes, sample_rate=_current_sample_rate, channels=1)
                        await utterance_audio_q.put(wav_bytes)
                    else:
                        await utterance_audio_q.put(b"")
                except Exception:
                    logger.exception("utterance_audio.finalize_failed")
                    with contextlib.suppress(Exception):
                        await utterance_audio_q.put(b"")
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
                    chunk = decode_and_resample(chunk, sample_rate)  # ensure 16k mono PCM16LE
                    _current_sample_rate = 16000
                else:
                    _current_sample_rate = 16000

                if recorder and chunk:
                    try:
                        recorder.feed_audio(chunk, original_sample_rate=16000)
                    except Exception as e:
                        logger.error(f"recorder.feed_audio_error: {e}")

                # --- NEW: accumulate PCM for the current utterance ---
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
