# from __future__ import annotations
# import os

# import time
# import re
# import uuid
# import json
# import base64
# import functools # NEW: For running sync code in executor

# import threading
# import contextlib
# from contextlib import aclosing
# from typing import Optional, List, Dict, Any, TypedDict # NEW: Added TypedDict
# from huggingface_hub import login
# import os, sys, types, importlib.machinery
# import asyncio

# token = os.getenv("HUGGINGFACE_HUB_TOKEN")
# if token:
#     login(token=token, add_to_git_credential=True)


# import asyncio

# import base64
# import logging
# import threading
# import queue as std_queue  # For thread-safe queues
# from typing import Optional, List, Dict, Any
# import numpy as np
# from scipy.signal import resample  # For resampling
# # pip install soundfile
# from RealtimeSTT import AudioToTextRecorder  # pip install RealtimeSTT

# from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse
# from starlette.websockets import WebSocketState

# # ---- RAG pipeline pieces (NOW USED) ----
# from rag_pipeline.index import EnhancedVectorIndex
# from rag_pipeline.config import MODEL_EMBED
# from rag_pipeline.knowledge import load_product_docs_from_json
# from enhanced_knowledge_base import create_comprehensive_knowledge_base
# from rag_pipeline.pipeline import EnhancedPipeline
# from rag_pipeline.cache import SemanticCache
# from rag_pipeline.memory import Memory

# # ---- NEW: Import CanvasAgent ----
# from rag_pipeline.canvas_agent import CanvasAgent, StoreJSON, RenderSpec

# # ---- Your app-specific schemas/session store (assumed present) ----
# from .schemas import ChatRequest, SessionResponse, HealthResponse
# from .session_manager import SessionStore

# # ---- Realtime STT and TTS pieces ----
# from RealtimeSTT import AudioToTextRecorder  # pip install RealtimeSTT
# from tts_stt.chunker import SentenceChunker
# from tts_stt.stt import stt_function
# # from tts_stt.tts import tts_stream
# from tts_stt.utils import CONTEXT_SEGMENTS

# import io
# import traceback
# import torch
# import soundfile as sf

# from csm_streaming.generator import load_csm_1b, Generator, Segment
# from tts_stt.config import DEVICE, SPEAKER, MAX_AUDIO_LENGTH_MS, TEMPERATURE, TOPK

# logger = logging.getLogger("voice-server")

# # Device fallback at load time
# _device = DEVICE if (DEVICE == "cpu" or torch.cuda.is_available()) else "cpu"
# if _device != DEVICE:
#     logger.warning("TTS: requested device '%s' not available; using '%s'", DEVICE, _device)


# tts_generator: Generator = load_csm_1b("cuda")




# # Tunables for streaming behavior
# _PACKET_MS = 600         # target duration per emitted WAV yield (~0.6s)
# _MIN_PACKET_MS = 300     # never emit smaller than this unless flushing tail
# _MAX_PACKET_MS = 1200    # allow bigger packets to reduce yield churn under bursty model chunks
# _FADE_MS = 0             # 0 = off; set small (e.g. 3–5) only if you ever hear clicks
# _USE_EMA_LEVELING = True # stabilize loudness a bit between yields
# _EMA_ALPHA = 0.15        # 0..1; lower = smoother/slower changes
# _TARGET_RMS = 0.05       # ~ -26 dBFS target energy (tweak to taste)
# _EPS = 1e-8
# # Frames are 80 ms each
# tts_generator._first_chunk_buffer_size = int(os.getenv("TTS_FIRST_CHUNK_FRAMES", "8"))   # ~640 ms TTFT
# tts_generator._stream_buffer_size      = int(os.getenv("TTS_STREAM_CHUNK_FRAMES", "20")) # ~1.6 s cadence
# tts_generator._use_half_codebooks_decode = bool(int(os.getenv("TTS_HALF_CODEBOOKS", "1")))  # 1=on, 0=off

# def _apply_optional_fades(x: np.ndarray, sr: int, fade_ms: int) -> None:
#     """In-place very short fade-in/out to reduce clicks (disabled by default)."""
#     if fade_ms <= 0:
#         return
#     n = int(sr * fade_ms / 1000)
#     if n < 2 or x.size < 2*n:
#         return
#     # linear ramps
#     ramp_in  = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
#     ramp_out = ramp_in[::-1]
#     x[:n]  *= ramp_in
#     x[-n:] *= ramp_out


# def _estimate_max_ms(text: str,
#                      wpm: int = 170,
#                      headroom: float = 1.65,
#                      min_ms: int = 1500,
#                      max_ms: int = 120_000) -> int:
#     n_words = len(re.findall(r"\b[\w']+\b", text))
#     if n_words == 0:
#         return min_ms
#     est = int((n_words / max(wpm, 1)) * 60_000 * headroom)
#     return max(min_ms, min(est, max_ms))


# def _ema_level(current: float, prev: float | None) -> float:
#     if prev is None:
#         return current
#     return _EMA_ALPHA * current + (1.0 - _EMA_ALPHA) * prev

# # async def tts_stream(text: str, segments: list[Segment] | None = None):
# #     """
# #     Async generator of WAV bytes.
# #     - Groups multiple model frames into ~600ms packets → far fewer mini-WAVs.
# #     - Keeps context stable. Uses dynamic-but-bounded max length.
# #     - Skips invalid/tiny/NaN chunks.
# #     - Optional EMA RMS leveling for consistent perceived loudness.
# #     """
# #     if not text:
# #         return
# #     try:
# #         if _device == "cuda" and torch.cuda.is_available():
# #             torch.cuda.empty_cache()
# #             torch.cuda.synchronize()

# #         # 1) Conditioning & duration
# #         context = segments if segments is not None else CONTEXT_SEGMENTS
# #         max_ms = _estimate_max_ms(text)
# #         # sensible bounds
# #         if max_ms < 1500:   max_ms = 1500
# #         if max_ms > 120_000: max_ms = 120_000

# #         sr = tts_generator.sample_rate
# #         target_packet = int(sr * _PACKET_MS / 1000)
# #         min_packet    = int(sr * _MIN_PACKET_MS / 1000)
# #         max_packet    = int(sr * _MAX_PACKET_MS / 1000)

# #         logger.info("TTS: start text_len=%d words=%d max_ms=%d packet_ms~%d",
# #                     len(text), len(text.split()), max_ms, _PACKET_MS)

# #         # 2) Accumulate model chunks, emit as larger WAV packets
# #         buf = []             # list[np.ndarray float32]
# #         buf_samples = 0
# #         yielded = 0
# #         ema_rms: float | None = None

# #         def _emit_packet(arr: np.ndarray):
# #             nonlocal yielded, ema_rms
# #             if arr.size == 0:
# #                 return None
# #             # Optional EMA leveling (light touch)
# #             if _USE_EMA_LEVELING:
# #                 rms = float(np.sqrt(np.mean(np.square(arr), dtype=np.float32)) + _EPS)
# #                 ema_rms = _ema_level(rms, ema_rms)
# #                 # bring EMA RMS toward target gently
# #                 if ema_rms > _EPS:
# #                     gain = _TARGET_RMS / ema_rms
# #                     # clamp gain to avoid pumping
# #                     gain = float(np.clip(gain, 0.5, 2.0))
# #                     arr = np.clip(arr * gain, -1.0, 1.0)

# #             # Optional micro fades (disabled by default)
# #             if _FADE_MS > 0:
# #                 _apply_optional_fades(arr, sr, _FADE_MS)

# #             # Encode one WAV
# #             mem = io.BytesIO()
# #             sf.write(mem, arr.astype(np.float32), sr, format="WAV")
# #             data = mem.getvalue()
# #             mem.close()

# #             if len(data) > MIN_WAV_BYTES:
# #                 yielded += 1
# #                 logger.debug("TTS: yield packet bytes=%d samples=%d", len(data), arr.size)
# #                 return data
# #             else:
# #                 logger.warning("TTS: too-small WAV packet (%d bytes)", len(data))
# #                 return None

# #         # 3) Stream from model
# #         for chunk in tts_generator.generate_stream(
# #             text=text,
# #             speaker=SPEAKER,
# #             context=context,
# #             max_audio_length_ms=max_ms,
# #             temperature=TEMPERATURE,
# #             topk=TOPK,
# #         ):
# #             if not isinstance(chunk, torch.Tensor):
# #                 continue
# #             if chunk.numel() < 100 or torch.isnan(chunk).any():
# #                 continue

# #             x = chunk.detach().cpu().float().numpy()  # [-1,1] float32 mono
# #             buf.append(x)
# #             buf_samples += x.shape[0]

# #             # Emit when we’ve got enough for a smooth packet
# #             if buf_samples >= target_packet or buf_samples >= max_packet:
# #                 # concatenate and (optionally) split remainder if excessively long
# #                 packet = np.concatenate(buf, dtype=np.float32) if len(buf) > 1 else buf[0]
# #                 buf.clear()
# #                 buf_samples = 0

# #                 # If the packet got too big, sub-slice into ~target_packet sized parts
# #                 start = 0
# #                 plen = packet.shape[0]
# #                 while plen - start > 0:
# #                     take = min(target_packet, plen - start)
# #                     # avoid ultra tiny emits (unless it's last piece)
# #                     if take < min_packet and (plen - start) > min_packet:
# #                         take = min_packet
# #                     sub = packet[start:start+take].copy()
# #                     start += take
# #                     wav_bytes = _emit_packet(sub)
# #                     if wav_bytes is not None:
# #                         yield wav_bytes

# #         # 4) Flush tail
# #         if buf_samples > 0:
# #             packet = np.concatenate(buf, dtype=np.float32) if len(buf) > 1 else buf[0]
# #             buf.clear()
# #             sub = packet.copy()
# #             wav_bytes = _emit_packet(sub)
# #             if wav_bytes is not None:
# #                 yield wav_bytes

# #         if yielded == 0:
# #             logger.error("TTS: no audio produced for text=%r", text[:120])

# #     except Exception:
# #         logger.error("TTS: exception\n%s", traceback.format_exc())
# #         return




# # async def tts_stream(text: str, segments: list[Segment] | None = None):
# #     """
# #     Async generator of WAV bytes (ONE SHOT).
# #     - Keeps your EMA RMS leveling and optional fades.
# #     - Writes directly into a single in-memory WAV and yields once at the end.
# #     - Same signature as tts_stream (different name to avoid breaking callers).
# #     """
# #     if not text:
# #         return
# #     try:
# #         print('NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN')
# #         print(text)
# #         print('NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN')
# #         if _device == "cuda" and torch.cuda.is_available():
# #             torch.cuda.empty_cache()
# #             torch.cuda.synchronize()

# #         # 1) Conditioning & duration (same bounds)
# #         context = segments if segments is not None else CONTEXT_SEGMENTS
# #         max_ms = _estimate_max_ms(text)
# #         if max_ms < 1500:    max_ms = 1500
# #         if max_ms > 120_000: max_ms = 120_000

# #         sr = tts_generator.sample_rate
# #         logger.info(
# #             "TTS(full): start text_len=%d words=%d max_ms=%d",
# #             len(text), len(text.split()), max_ms
# #         )

# #         # 2) Prepare in-memory WAV writer (constant memory)
# #         buf = io.BytesIO()
# #         wrote_any = False
# #         ema_rms: float | None = None

# #         with sf.SoundFile(buf, mode="w", samplerate=sr, channels=1, format="WAV", subtype="PCM_16") as wf:
# #             # 3) Consume model stream completely
# #             for chunk in tts_generator.generate_stream(
# #                 text=text,
# #                 speaker=SPEAKER,
# #                 context=context,
# #                 max_audio_length_ms=max_ms,
# #                 temperature=TEMPERATURE,
# #                 topk=TOPK,
# #             ):
# #                 if not isinstance(chunk, torch.Tensor):
# #                     continue
# #                 if chunk.numel() < 10 or torch.isnan(chunk).any():
# #                     continue

# #                 # float32 mono in [-1, 1]
# #                 x = chunk.detach().cpu().float().numpy()

# #                 # --- keep your EMA leveling exactly the same semantics ---
# #                 if _USE_EMA_LEVELING:
# #                     rms = float(np.sqrt(np.mean(np.square(x), dtype=np.float32)) + _EPS)
# #                     ema_rms = _ema_level(rms, ema_rms)
# #                     if ema_rms > _EPS:
# #                         gain = _TARGET_RMS / ema_rms
# #                         gain = float(np.clip(gain, 0.5, 2.0))  # clamp
# #                         x = np.clip(x * gain, -1.0, 1.0)

# #                 if _FADE_MS > 0:
# #                     _apply_optional_fades(x, sr, _FADE_MS)

# #                 # write straight into the one WAV file
# #                 wf.write(x)
# #                 wrote_any = True

# #         if not wrote_any:
# #             logger.error("TTS(full): no audio produced for text=%r", text[:120])
# #             return

# #         data = buf.getvalue()
# #         buf.close()

# #         if len(data) > MIN_WAV_BYTES:
# #             logger.debug("TTS(full): yield one packet bytes=%d", len(data))
# #             yield data
# #         else:
# #             logger.warning("TTS(full): final WAV too small (%d bytes)", len(data))

# #     except Exception:
# #         logger.error("TTS(full): exception\n%s", traceback.format_exc())
# #         return



# import io, wave
# import numpy as np


# MIN_WAV_BYTES = 44 # keep your constant

# def _on_chunk_generated(_chunk):
#         nonlocal first_logged
#         if not first_logged:
#             first_logged = True
#             logger.info("tts_first_chunk_ms=%d", int((time.perf_counter() - t0) * 1000))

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



# # async def tts_stream(text: str, segments: list[Segment] | None = None):
# #     """
# #     Async generator of WAV bytes.
# #     - max_audio_length_ms is dynamic based on word count.
# #     - Skips invalid/tiny/NaN chunks.
# #     """
# #     if not text:
# #         return
# #     try:
# #         if _device == "cuda" and torch.cuda.is_available():
# #             torch.cuda.empty_cache()
# #             torch.cuda.synchronize()

# #         max_ms = _estimate_max_ms(text)
# #         yielded = 0
# #         logger.info("TTS: start text_len=%d words=%d max_ms=%d",
# #                     len(text), len(text.split()), max_ms)

# #         for chunk in tts_generator.generate_stream(
# #             text=text,
# #             speaker=SPEAKER,
# #             context=segments or [],
# #             max_audio_length_ms=max_ms,
# #             temperature=TEMPERATURE,
# #             topk=TOPK,
# #         ):
# #             if not isinstance(chunk, torch.Tensor):
# #                 continue
# #             if chunk.numel() < 100 or torch.isnan(chunk).any():
# #                 continue
            

# #             buf = io.BytesIO()
# #             try:
# #                 sf.write(
# #                     buf,
# #                     chunk.detach().cpu().float().numpy(),
# #                     tts_generator.sample_rate,
# #                     format="WAV",
# #                 )
# #                 data = buf.getvalue()
# #                 if len(data) > MIN_WAV_BYTES:
# #                     yielded += 1
# #                     logger.debug("TTS: yield chunk bytes=%d", len(data))
# #                     yield data
# #                 else:
# #                     logger.warning("TTS: too-small WAV chunk (%d bytes)", len(data))
# #             finally:
# #                 buf.close()

# #         if yielded == 0:
# #             logger.error("TTS: no audio produced for text=%r", text[:120])

# #     except Exception:
# #         logger.error("TTS: exception\n%s", traceback.format_exc())
# #         return
# # ------------------------------------------------------------------
# # App + logging
# # ------------------------------------------------------------------
# app = FastAPI(title="Canvas Agent API", version="1.0.0")
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
# )

# logger = logging.getLogger("voice-server")
# if not logger.handlers:
#     logging.basicConfig(level=logging.INFO)

# MIN_WAV_BYTES = 44  # WAV header size

# def _valid_wav(b: bytes) -> bool:
#     return bool(b) and len(b) > MIN_WAV_BYTES


# class AppState:
#     # NEW: We store the shared RAG index globally
#     shared_index: Optional[EnhancedVectorIndex] = None
    
#     # We store the store's JSON data globally
#     store_json: Optional[StoreJSON] = None
#     session_store: Optional[SessionStore] = None

# state = AppState()

# # ------------------------------------------------------------------
# # System prompt (No longer used by CanvasAgent, but kept for reference)
# # ------------------------------------------------------------------
# SYSTEM_PROMPT = """You are Store Assistant AI. ...""" # (Original prompt)

# # ------------------------------------------------------------------
# # Helpers
# # ------------------------------------------------------------------
# TURN_TIMEOUT_SEC = 60

# def _trim_messages(messages: list, max_len: int = 40) -> None:
#     if len(messages) > max_len:
#         del messages[:-max_len]

# async def send_json_safe(ws: WebSocket, payload: dict, lock: asyncio.Lock, logger: logging.Logger) -> bool:
#     if ws.client_state != WebSocketState.CONNECTED:
#         return False
#     try:
#         async with lock:
#             await ws.send_json(payload)
#         return True
#     except Exception as e:
#         logger.warning("send_json_failed", exc_info=e)
#         return False

# async def q_put_or_drop(q: asyncio.Queue, item, name: str, logger: logging.Logger):
#     try:
#         q.put_nowait(item)
#     except asyncio.QueueFull:
#         logger.warning("queue_full_drop", extra={"queue": name})

# def decode_and_resample(audio_data: bytes, original_sample_rate: int, target_sample_rate: int = 16000) -> bytes:
#     if not audio_data:
#         return b""
#     if original_sample_rate == target_sample_rate:
#         return audio_data
#     try:
#         audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
#         num_target_samples = int(len(audio_np) * target_sample_rate / original_sample_rate)
#         resampled_audio = resample(audio_np, num_target_samples)
#         resampled_audio = np.clip(np.round(resampled_audio), -32768, 32767).astype(np.int16)
#         return resampled_audio.tobytes()
#     except Exception as e:
#         logger.error(f"Resampling error: {e}")
#         return b''

# # ------------------------------------------------------------------
# # RAG pipeline bootstrap (NOW USED)
# # ------------------------------------------------------------------

# def build_shared_index() -> EnhancedVectorIndex:
#     """Loads and builds the RAG vector index."""
#     logger.info("Starting to build shared RAG index...")
#     index = EnhancedVectorIndex(MODEL_EMBED)
    
#     # Find product.json relative to this file
#     root_dir = os.path.dirname(os.path.abspath(__file__))
#     product_json_path = os.path.join(root_dir, "..", "product.json")
    
#     if not os.path.exists(product_json_path):
#         logger.error(f"product.json not found at {product_json_path} for RAG")
#         logger.info("Using built-in demo dataset for RAG.")
#         product_docs = create_comprehensive_knowledge_base()
#     else:
#         logger.info(f"Loading RAG docs from {product_json_path}")
#         product_docs = load_product_docs_from_json(product_json_path)

#     if not product_docs:
#         raise RuntimeError("No product documents found for RAG index.")
        
#     index.add_product_docs(product_docs)
#     index.build()
#     logger.info(f"Shared RAG index built with {len(product_docs)} documents.")
#     return index

# # NEW: Function to load the store JSON
# def load_store_json() -> StoreJSON:
#     """Loads the product.json data."""
#     # Assumes product.json is in the root 'gemini' folder
#     root_dir = os.path.dirname(os.path.abspath(__file__))
#     product_json_path = os.path.join(root_dir, "..", "product.json")
    
#     store_data: StoreJSON = {}
#     if os.path.exists(product_json_path):
#         logger.info(f"Loading StoreJSON from {product_json_path}")
#         try:
#             with open(product_json_path, "r") as f:
#                 store_data = json.load(f)
#             logger.info(f"Loaded {len(store_data.get('products', []))} products from JSON.")
#         except Exception as e:
#             logger.error(f"Failed to load product.json: {e}")
#             raise
#     else:
#         logger.error(f"product.json not found at {product_json_path}")
#         raise FileNotFoundError(f"product.json not found at {product_json_path}")
        
#     return store_data

# # NEW: Define a type for the combined pipeline object
# class SessionPipelines(TypedDict):
#     rag_pipeline: EnhancedPipeline
#     canvas_agent: CanvasAgent

# # REPLACED: pipeline_factory now creates BOTH pipelines
# def pipeline_factory() -> SessionPipelines:
#     """Factory to create new RAG and CanvasAgent pipelines for a session."""
#     assert state.store_json is not None, "Store JSON not initialized"
#     assert state.shared_index is not None, "Shared RAG index not initialized"
    
#     # 1. Create RAG pipeline components
#     rag_cache = SemanticCache()
#     rag_memory = Memory()
#     rag_pipeline = EnhancedPipeline(state.shared_index, rag_cache, rag_memory)
    
#     # 2. Create CanvasAgent
#     def on_cache_update(cache: Dict[str, Any]):
#         # This callback can be used for logging or persistence
#         logger.debug(f"CanvasAgent cache updated: {cache}")
#         pass
        
#     canvas_agent = CanvasAgent(store_json=state.store_json, on_cache_update=on_cache_update)
    
#     # 3. Return both in a dictionary
#     return {"rag_pipeline": rag_pipeline, "canvas_agent": canvas_agent}


# @app.on_event("startup")
# async def on_startup():
#     # NEW: Load RAG index
#     state.shared_index = build_shared_index()
    
#     # Load store JSON for CanvasAgent
#     state.store_json = load_store_json()
    
#     # Session store will now create sessions with BOTH pipelines
#     state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)
    
#     for seg in CONTEXT_SEGMENTS:
#         logger.info("context_segment_loaded", extra={"speaker": getattr(seg, "speaker", None), "len": len(seg.audio)})

# # ------------------------------------------------------------------
# # Health + session mgmt
# # ------------------------------------------------------------------
# @app.get("/healthz", response_model=HealthResponse)
# async def healthz():
#     return HealthResponse()

# @app.post("/sessions", response_model=SessionResponse)
# async def create_session():
#     assert state.session_store is not None
#     session_id = await state.session_store.create()
#     return SessionResponse(session_id=session_id)

# @app.delete("/sessions/{session_id}")
# async def delete_session(session_id: str):
#     assert state.session_store is not None
#     deleted = await state.session_store.delete(session_id)
#     if not deleted:
#         raise HTTPException(status_code=404, detail="Session not found")
#     return JSONResponse({"deleted": True})

# def _require_session(session_id: Optional[str]):
#     if not session_id:
#         raise HTTPException(status_code=401, detail="Missing X-Session-Id")

# @app.post("/chat")
# async def chat(req: ChatRequest, x_session_id: Optional[str] = Header(None)):
#     """
#     Modified text endpoint to use BOTH pipelines.
#     Note: This is non-streaming.
#     """
#     assert state.session_store is not None
#     _require_session(x_session_id)
#     session = await state.session_store.get(x_session_id)  # type: ignore[arg-type]
#     if not session:
#         raise HTTPException(status_code=401, detail="Invalid session")
    
#     try:
#         # session.pipeline is now a SessionPipelines (dict)
#         rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]
#         canvas_agent: CanvasAgent = session.pipeline["canvas_agent"]

#         # 1. Get RAG response (speech)
#         # Note: .handle() is sync, run in thread
#         loop = asyncio.get_running_loop()
#         rag_result = await loop.run_in_executor(
#             None, functools.partial(rag_pipeline.handle, req.query)
#         )
#         speak_text = (rag_result.get("answer", "")).strip()
        
#         # 2. Update CanvasAgent with the full turn
#         canvas_agent.add("user", req.query)
#         if speak_text:
#             canvas_agent.add("assistant", speak_text)
        
#         # 3. Get CanvasAgent response (UI)
#         canvas_spec = await canvas_agent.generate() # This returns RenderSpec

#         # 4. Combine results for the text response
#         combined_response = {
#             "canvas_spec": canvas_spec,
#             "speak_text": speak_text,
#             "rag_metadata": {
#                 "intent": rag_result.get("intent"),
#                 "category": rag_result.get("category"),
#                 "cached": rag_result.get("cached"),
#                 "tools_used": rag_result.get("tools_used"),
#             }
#         }
            
#         return JSONResponse(combined_response)
#     except Exception as exc:
#         logger.exception("Chat endpoint error")
#         raise HTTPException(status_code=500, detail=str(exc))

# # ------------------------------------------------------------------
# # Simple debug TTS endpoint
# # ------------------------------------------------------------------
# @app.get("/debug/tts")
# async def debug_tts(text: str = "Hello from TTS"):
#     async for b in tts_stream(text, segments=CONTEXT_SEGMENTS):
#         if _valid_wav(b):
#             return StreamingResponse(io.BytesIO(b), media_type="audio/wav")
#     return PlainTextResponse("No audio produced", status_code=500)

# # ------------------------------------------------------------------
# # WS: /ws/chat (text streaming) - THIS WILL NO LONGER WORK
# # ------------------------------------------------------------------
# @app.websocket("/ws/chat")
# async def ws_chat(websocket: WebSocket):
#     # This endpoint is designed for the RAG pipeline's streaming callback,
#     # which the CanvasAgent does not use.
#     await websocket.accept()
#     await websocket.send_json({
#         "type": "error", 
#         "data": "This text streaming endpoint is not supported by the CanvasAgent. Use /ws/voice."
#     })
#     await websocket.close(code=1008)
#     return

# @app.websocket("/ws/voice")
# async def websocket_endpoint(websocket: WebSocket):
#     await websocket.accept()
#     logger.info("voice_ws.accepted")

#     loop = asyncio.get_running_loop()

#     # ---- Session guard ----
#     session_id = websocket.headers.get("X-Session-Id") or websocket.query_params.get("session_id")
#     if not session_id:
#         await websocket.close(code=1008)
#         return

#     assert state.session_store is not None
#     session = await state.session_store.get(session_id)
#     if not session:
#         await websocket.close(code=1008)
#         return

#     # ---- Per-connection state ----
#     messages = [{"role": "system", "content": "CanvasAgent session"}]
#     ws_send_lock = asyncio.Lock()
#     transcripts_q: asyncio.Queue[str] = asyncio.Queue(maxsize=4)   # user utterances
#     events_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)     # VAD/recorder events
#     cancel_tts_event = asyncio.Event()                             # cancel ongoing TTS
#     stop_event = asyncio.Event()                                   # connection teardown
#     tts_active = asyncio.Event()                                   # true while we are streaming TTS

#     recorder = None
#     recorder_ready = threading.Event()
#     recorder_stop = threading.Event()

#     def _trim_messages(max_len: int = 40) -> None:
#         nonlocal messages
#         if len(messages) > max_len:
#             del messages[:-max_len]

#     # ---------- Worker 1: LLM + STREAMING TTS ----------
#     async def llm_worker_main():
#         logger.info("llm_worker.start")
#         current_turn_task: asyncio.Task | None = None

#         async def handle_turn(transcript: str):
#             turn_id = uuid.uuid4().hex[:8]
#             t0 = time.perf_counter()
#             _trim_messages()

#             # Echo user's transcript
#             if not await send_json_safe(websocket, {"type": "user_transcript", "data": transcript}, ws_send_lock, logger):
#                 stop_event.set(); return

#             # Pipelines
#             rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]
#             canvas_agent: CanvasAgent = session.pipeline["canvas_agent"]

#             # -------- streaming queues --------
#             token_q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)  # tokens from RAG
#             tts_q: asyncio.Queue[str]   = asyncio.Queue(maxsize=64)   # completed chunks for TTS
#             STREAM_END = object()

#             # -------- Canvas (user-only) in parallel, emit ASAP --------

#             # Local message list (no assistant text added here)
#             messages.append({"role": "user", "content": transcript})
#             _trim_messages()

#             # -------- start RAG with stream_callback -> token_q --------
#             ttft_trigger = False  # guard for first token
            
#             def _stream_cb(tok: str) -> None:
#                 nonlocal ttft_trigger
#                 if not tok:
#                     return
#                 try:
#                     if not ttft_trigger:
#                         ttft_trigger = True
#                         ttft_ms = int((time.perf_counter() - t0) * 1000)
#                         logger.info("metrics.ttft_ms: %d", ttft_ms)

                    

#                     asyncio.run_coroutine_threadsafe(token_q.put(tok), loop)
#                 except Exception:
#                     pass

#             rag_future = loop.run_in_executor(None, functools.partial(rag_pipeline.handle, transcript, _stream_cb))

#             # -------- chunker consumer: tokens -> chunks -> tts_q --------
#             chunker = SentenceChunker( min_chunk_words= 1, max_chunk_words= 11)

#             async def chunker_consumer():
#                 buf = []
#                 time_start = time.perf_counter()
#                 counter = 0
#                 while True:
#                     counter += 1

#                     item = await token_q.get()

#                     print('LLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL')
#                     print(item)
#                     print('print item above obtained in chunker_consumer in seconds :', time.perf_counter() - time_start)
#                     print('LLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL')
#                     time_start = time.perf_counter()
#                     if item is STREAM_END:
#                         # flush tail
#                         tail = chunker.flush_unterminated()
#                         if tail.strip():
#                             await tts_q.put(tail.strip())
#                         await tts_q.put(STREAM_END)
#                         return
#                     buf.append(item)
#                     delta = "".join(buf)
#                     buf.clear()
#                     chunks = chunker.feed(delta)
#                     for ch in chunks:
#                         if ch and ch.strip():
#                             await tts_q.put(ch.strip())

#             # -------- TTS sender: read chunk strings -> stream WAV packets --------
#             async def tts_sender():
#                 while True:
#                     ch = await tts_q.get()
#                     if ch is STREAM_END:
#                         break
#                     if cancel_tts_event.is_set() or stop_event.is_set():
#                         break
#                     try:
#                         tts_active.set()
#                         audio_chunks = 0
#                         gen_chunk_count = 0
#                         time_for_tts_start = time.perf_counter()
#                         async with aclosing(tts_stream(ch, segments=CONTEXT_SEGMENTS)) as gen:

#                             async for audio_bytes in gen:
#                                 if gen_chunk_count == 0:
#                                     logger.info("time for first chunk of tts to_tts_start_ms=%d", int((time.perf_counter()-time_for_tts_start)*1000))
#                                     gen_chunk_count += 1
#                                 if cancel_tts_event.is_set() or stop_event.is_set():
#                                     break
#                                 if not audio_bytes or len(audio_bytes) <= MIN_WAV_BYTES:
#                                     continue
#                                 ok = await send_json_safe(
#                                     websocket,
#                                     {"type": "audio_chunk", "data": base64.b64encode(audio_bytes).decode("utf-8")},
#                                     ws_send_lock, logger
#                                 )
#                                 if not ok:
#                                     return
#                                 audio_chunks += 1
#                         logger.info("TTS: chunk_done chunks_sent=%d words=%d", audio_chunks, len(ch.split()))
#                     except Exception:
#                         logger.exception("tts_stream_error")
#                     finally:
#                         tts_active.clear()

#             # -------- run consumers, wait for RAG completion --------
#             chunk_task = asyncio.create_task(chunker_consumer())
#             tts_task   = asyncio.create_task(tts_sender())

#             t_canvas = time.perf_counter()
#             canvas_agent.add("user", transcript)
#             ui_task = asyncio.create_task(canvas_agent.generate())
#             await send_json_safe(websocket, {"type": "canvas_update", "data": {"component": "Loading", "props": {}}}, ws_send_lock, logger)
#             try:
#                 render_spec = await ui_task
#             except Exception:
#                 logger.exception(f"CanvasAgent.generate() failed for turn {turn_id}")
#                 render_spec = None
#                 await send_json_safe(websocket, {"type": "error", "data": "canvas_agent_error"}, ws_send_lock, logger)

#             component_json = {
#                 "component": (render_spec or {}).get("component"),
#                 "props": (render_spec or {}).get("props", {})
#             }
#             if not await send_json_safe(websocket, {"type": "canvas_update", "data": component_json}, ws_send_lock, logger):
#                 stop_event.set(); return


#             speak_text = ""
#             try:
#                 rag_result = await rag_future
#                 speak_text = (rag_result.get("answer") or "").strip()
#                 # Optional: show full text once available
#                 if speak_text:
#                     await send_json_safe(websocket, {"type": "text_chunk", "data": speak_text}, ws_send_lock, logger)
#             except Exception:
#                 logger.exception(f"RAG Pipeline .handle() failed for turn {turn_id}")
#                 await send_json_safe(websocket, {"type": "error", "data": "rag_pipeline_error"}, ws_send_lock, logger)
#             finally:
#                 # signal end of token stream
#                 try:
#                     await token_q.put(STREAM_END)
#                 except Exception:
#                     pass

#             # drain streaming pipeline
#             with contextlib.suppress(asyncio.CancelledError):
#                 await chunk_task
#             with contextlib.suppress(asyncio.CancelledError):
#                 await tts_task

#             # Final transcript + turn_end
#             if speak_text:
#                 await send_json_safe(websocket, {"type": "assistant_transcript", "data": speak_text}, ws_send_lock, logger)
#             await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)

#             cancel_tts_event.clear()
#             logger.info("turn_done", extra={"turn_id": turn_id, "latency_ms": int((time.perf_counter()-t0)*1000)})

#         # consume transcripts
#         while not stop_event.is_set():
#             transcript = await transcripts_q.get()
#             if transcript is None:
#                 break
#             transcript = transcript.strip()
#             if not transcript:
#                 continue

#             # barge-in: cancel prior turn if speaking
#             if current_turn_task and not current_turn_task.done():
#                 cancel_tts_event.set()
#                 current_turn_task.cancel()
#                 with contextlib.suppress(asyncio.CancelledError):
#                     await asyncio.wait_for(current_turn_task, timeout=1.0)

#             current_turn_task = asyncio.create_task(handle_turn(transcript))

#         logger.info("llm_worker.stop")

#     # ---------- Worker 2: Event sender (ONLY cancels on real recording) ----------
#     async def event_sender():
#         logger.info("event_sender.start")
#         while not stop_event.is_set():
#             evt = await events_q.get()
#             if evt is None:
#                 break

#             etype = evt.get("type")

#             # Cancel TTS only when user actually starts recording a new utterance
#             if etype == "recording_start":
#                 if tts_active.is_set():
#                     logger.info("barge_in: recording_start -> cancel_tts")
#                     cancel_tts_event.set()
#                     await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)
#                 # forward event
#                 await send_json_safe(websocket, evt, ws_send_lock, logger)
#                 continue

#             # Forward other events as-is (vad_start/stop, realtime, etc.)
#             if not await send_json_safe(websocket, evt, ws_send_lock, logger):
#                 stop_event.set()
#                 break

#         logger.info("event_sender.stop")

#     # ---------- Recorder thread ----------
#     def recorder_worker(loop_):
#         nonlocal recorder
#         try:
#             rec = AudioToTextRecorder(
#                 model="base.en",
#                 device="cpu",
#                 realtime_model_type="tiny.en",
#                 language="en",
#                 enable_realtime_transcription=True,
#                 use_main_model_for_realtime=False,
#                 realtime_processing_pause=0.15,
#                 init_realtime_after_seconds=0.2,
#                 silero_sensitivity=0.4,
#                 webrtc_sensitivity=3,
#                 post_speech_silence_duration=0.6,
#                 min_length_of_recording=0.8,
#                 min_gap_between_recordings=0.0,
#                 silero_deactivity_detection=True,
#                 early_transcription_on_silence=0.25,
#                 use_microphone=False,
#                 spinner=False,
#                 on_realtime_transcription_update=lambda txt: asyncio.run_coroutine_threadsafe(
#                     q_put_or_drop(events_q, {"type": "realtime", "data": txt}, "events", logger), loop_),
#                 on_recording_start=lambda: asyncio.run_coroutine_threadsafe(
#                     q_put_or_drop(events_q, {"type": "recording_start"}, "events", logger), loop_),
#                 on_recording_stop=lambda: asyncio.run_coroutine_threadsafe(
#                     q_put_or_drop(events_q, {"type": "recording_stop"}, "events", logger), loop_),
#                 on_vad_start=lambda: asyncio.run_coroutine_threadsafe(
#                     q_put_or_drop(events_q, {"type": "vad_start"}, "events", logger), loop_),
#                 on_vad_stop=lambda: asyncio.run_coroutine_threadsafe(
#                     q_put_or_drop(events_q, {"type": "vad_stop"}, "events", logger), loop_),
#             )
#             recorder = rec
#             recorder_ready.set()

#             def full_sentence_callback(text: str):
#                 asyncio.run_coroutine_threadsafe(
#                     q_put_or_drop(transcripts_q, text, "transcripts", logger), loop_)
#                 asyncio.run_coroutine_threadsafe(
#                     q_put_or_drop(events_q, {"type": "fullSentence", "data": text}, "events", logger), loop_)

#             while not recorder_stop.is_set():
#                 try:
#                     rec.text(full_sentence_callback)
#                 except Exception as e:
#                     logger.error(f"Recorder error: {e}")
#                     time.sleep(0.1) # prevent hot-loop
#             logger.info("Recorder worker loop exited.")
#         finally:
#             recorder_ready.set()
#             if recorder:
#                 recorder.shutdown()
#                 recorder = None
#             logger.info("Recorder worker thread finished.")

#     recorder_thread = threading.Thread(target=recorder_worker, args=(loop,), daemon=True)
#     recorder_thread.start()

#     # ---------- Main receive loop ----------
#     try:
#         if not recorder_ready.wait(timeout=5.0):
#             logger.error("Recorder thread failed to start in time.")
#             raise Exception("Recorder failed")
        
#         llm_task = asyncio.create_task(llm_worker_main())
#         event_task = asyncio.create_task(event_sender())

#         while not stop_event.is_set():
#             try:
#                 message = await websocket.receive()
#             except WebSocketDisconnect:
#                 logger.info("voice_ws.client_disconnected")
#                 break
#             except Exception as e:
#                 logger.error(f"voice_ws.receive_error: {e}")
#                 break

#             if message["type"] == "websocket.disconnect":
#                 break

#             if message["type"] == "websocket.receive":
#                 if "bytes" not in message or message["bytes"] is None:
#                     continue
#                 raw = message["bytes"]
#                 if len(raw) < 4:
#                     logger.debug("frame_too_small")
#                     continue

#                 md_len = int.from_bytes(raw[:4], "little", signed=False)
#                 if md_len > len(raw) - 4:
#                     logger.warning("bad_metadata_length", extra={"md_len": md_len, "frame_len": len(raw)})
#                     continue

#                 meta_json = raw[4:4+md_len].decode("utf-8", errors="ignore") if md_len else ""
#                 chunk = raw[4+md_len:]

#                 try:
#                     metadata = json.loads(meta_json) if meta_json else {}
#                 except json.JSONDecodeError:
#                     logger.warning("bad_metadata_json")
#                     metadata = {}

#                 sample_rate = int(metadata.get("sampleRate", 16000))
#                 if sample_rate != 16000:
#                     chunk = decode_and_resample(chunk, sample_rate)

#                 if recorder and chunk:
#                     try:
#                         recorder.feed_audio(chunk, original_sample_rate=16000)
#                     except Exception as e:
#                         logger.error(f"recorder.feed_audio_error: {e}")

#     finally:
#         # ---- Cleanup ----
#         logger.info("Starting websocket cleanup...")
#         stop_event.set()
#         cancel_tts_event.set()
#         for q, sentinel in ((transcripts_q, None), (events_q, None)):
#             try:
#                 q.put_nowait(sentinel)
#             except Exception:
#                 pass

#         recorder_stop.set()
#         if recorder:
#             with contextlib.suppress(Exception):
#                 recorder.shutdown()
#         if recorder_thread.is_alive():
#             recorder_thread.join(timeout=2.0)

#         # cancel background tasks
#         all_tasks = [t for t in [locals().get("llm_task"), locals().get("event_task")] if t]
#         for t in all_tasks:
#             t.cancel()
#         with contextlib.suppress(Exception):
#             await asyncio.gather(*all_tasks, return_exceptions=True)

#         if websocket.client_state == WebSocketState.CONNECTED:
#             with contextlib.suppress(Exception):
#                 await websocket.close(code=1000)
#         logger.info("voice_ws.cleaned_up")



# server.py
from __future__ import annotations

# ============================================================
#   HARDEN CUDA BEHAVIOR *BEFORE* ANY TORCH / MODEL IMPORTS
# ============================================================
import os as _os
_os.environ.setdefault("TORCHINDUCTOR_CUDAGRAPHS", "0")
_os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
_os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch as _torch
def _no_empty_cache(): return None
try:
    import torch.cuda as _tc
    _tc.empty_cache = _no_empty_cache
except Exception:
    pass
try:
    _torch._C._cuda_emptyCache = lambda: None  # type: ignore[attr-defined]
except Exception:
    pass
try:
    import torch._dynamo as _d
    _d.config.suppress_errors = True
    _d.reset()
    _d.disable()
except Exception:
    pass

# ==========================
# Standard & third-party
# ==========================
import re, io, uuid, json, base64, time, asyncio, logging, contextlib, threading, functools, traceback
from contextlib import aclosing
from typing import Optional, List, Dict, Any, TypedDict, Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample
from huggingface_hub import hf_hub_download

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse
from starlette.websockets import WebSocketState

# ==========================
# Your project modules
# ==========================
from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.config import MODEL_EMBED
from rag_pipeline.knowledge import load_product_docs_from_json
from enhanced_knowledge_base import create_comprehensive_knowledge_base
from rag_pipeline.pipeline import EnhancedPipeline
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory
from rag_pipeline.canvas_agent import CanvasAgent, StoreJSON, RenderSpec

from .schemas import ChatRequest, SessionResponse, HealthResponse
from .session_manager import SessionStore

# STT/TTS glue
from RealtimeSTT import AudioToTextRecorder
from tts_stt.utils import CONTEXT_SEGMENTS  # List[Segment] audio contexts

# CSM streaming TTS generator
from csm_streaming.generator import load_csm_1b, Generator, Segment

# Config
from tts_stt.config import DEVICE, SPEAKER, MAX_AUDIO_LENGTH_MS, TEMPERATURE, TOPK

# ==========================
# Downloads / init logs
# ==========================
print("Downloading CSM Model")
print(hf_hub_download('sesame/csm-1b', 'model.safetensors', token=_os.getenv('HUGGINGFACE_HUB_TOKEN')))

# ==========================
# App bootstrap
# ==========================
logger = logging.getLogger("voice-server")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Canvas Agent API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

# WAV framing
MIN_WAV_BYTES = 44  # PCM16 WAV header
def _valid_wav(b: bytes) -> bool:
    return bool(b) and len(b) > MIN_WAV_BYTES

# ==========================
# Device & TTS Generator  (CSM on CUDA:0; STT stays CPU)
# ==========================
import torch

USE_CUDA = torch.cuda.is_available()
TTS_DEVICE = "cuda:0" if USE_CUDA else "cpu"
if DEVICE != TTS_DEVICE:
    logger.warning("TTS device override: requested=%s, using=%s", DEVICE, TTS_DEVICE)

# Load CSM once on the chosen device
tts_generator: Generator = load_csm_1b(TTS_DEVICE)

# Streaming tunables
tts_generator._first_chunk_buffer_size = int(_os.getenv("TTS_FIRST_CHUNK_FRAMES", "8"))    # ≈640 ms TTFT
tts_generator._stream_buffer_size      = int(_os.getenv("TTS_STREAM_CHUNK_FRAMES", "20"))  # ≈1.6 s cadence
tts_generator._use_half_codebooks_decode = bool(int(_os.getenv("TTS_HALF_CODEBOOKS", "1")))

# Keep Moshi audio tokenizer on the SAME device as the model; warm it up there
try:
    atok = getattr(tts_generator, "_audio_tokenizer", None)
    if atok is not None:
        atok.to(TTS_DEVICE)
        with torch.inference_mode():
            sr = 24_000
            dummy = torch.zeros(1, 1, sr * 2, dtype=torch.float32, device=TTS_DEVICE)
            _ = atok.encode(dummy)  # warm-up compile/graphs ON THE SAME DEVICE
        tts_generator._audio_tokenizer = atok
        logger.info("CSM tokenizer pinned & warmed on %s", TTS_DEVICE)
except Exception as e:
    logger.warning("CSM tokenizer device/warmup failed: %s", e)

# ==========================
# Audio packetization / leveling
# ==========================
_PACKET_MS       = int(_os.getenv("TTS_PACKET_MS", "600"))
_MIN_PACKET_MS   = int(_os.getenv("TTS_MIN_PACKET_MS", "300"))
_MAX_PACKET_MS   = int(_os.getenv("TTS_MAX_PACKET_MS", "1200"))
_FADE_MS         = int(_os.getenv("TTS_FADE_MS", "0"))       # 0=off
_USE_EMA_LEVELING= bool(int(_os.getenv("TTS_USE_EMA", "1")))
_EMA_ALPHA       = float(_os.getenv("TTS_EMA_ALPHA", "0.15"))
_TARGET_RMS      = float(_os.getenv("TTS_TARGET_RMS", "0.05"))  # ~ -26 dBFS
_EPS             = 1e-8

def _apply_optional_fades(x: np.ndarray, sr: int, fade_ms: int) -> None:
    if fade_ms <= 0: return
    n = int(sr * fade_ms / 1000)
    if n < 2 or x.size < 2*n: return
    ramp_in  = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
    ramp_out = ramp_in[::-1]
    x[:n]  *= ramp_in
    x[-n:] *= ramp_out

def _ema_level(current: float, prev: float | None) -> float:
    return _EMA_ALPHA * current + (1.0 - _EMA_ALPHA) * prev if prev is not None else current

def _wav_from_f32(x: np.ndarray, sr: int) -> bytes:
    mem = io.BytesIO()
    sf.write(mem, x.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    data = mem.getvalue()
    mem.close()
    return data

def _estimate_max_ms(text: str, wpm: int = 170, headroom: float = 1.45,
                     min_ms: int = 1500, max_ms: int = 120_000) -> int:
    n_words = len(re.findall(r"\b[\w']+\b", text))
    if n_words == 0:
        return min_ms
    est = int((n_words / max(wpm, 1)) * 60_000 * headroom)
    return max(min_ms, min(est, max_ms))

# ==========================
# Safer live text assembly
# ==========================
class TimedAssembler:
    _PUNCT_END = re.compile(r"[\.!\?…：:；;)\]](?:\s|$)")
    def __init__(self, min_words=8, max_words=44, stale_flush_ms=500, soft_stale_ms=300):
        self.min_words      = min_words
        self.max_words      = max_words
        self.stale_flush_ms = stale_flush_ms
        self.soft_stale_ms  = soft_stale_ms
        self.buf: str       = ""
        self.last_feed_ts   = time.perf_counter()
        self.last_emit_ts   = self.last_feed_ts

    @staticmethod
    def _norm_join(prev: str, delta: str) -> str:
        if not delta: return prev
        if prev and not prev.endswith((" ", "\n")):
            if (prev[-1].isalnum() or prev[-1] == "'") and (delta[0].isalnum() or delta[0] == "'"):
                delta = " " + delta
        return prev + delta

    @staticmethod
    def _word_count(s: str) -> int:
        return len(re.findall(r"\b[\w']+\b", s))

    def feed(self, delta: str) -> List[str]:
        now = time.perf_counter()
        self.last_feed_ts = now
        self.buf = self._norm_join(self.buf, delta)
        outs: List[str] = []

        # Boundary-based flush
        if self._PUNCT_END.search(self.buf) and self._word_count(self.buf) >= self.min_words:
            m = list(self._PUNCT_END.finditer(self.buf))
            if m:
                cut = m[-1].end()
                emit, tail = self.buf[:cut].strip(), self.buf[cut:].lstrip()
                if emit:
                    outs.append(emit); self.buf = tail; self.last_emit_ts = now
            return outs

        # Hard budget
        if self._word_count(self.buf) >= self.max_words:
            idx = self.buf.rfind(" ")
            emit = self.buf[:idx].strip() if idx > 0 else self.buf.strip()
            if emit:
                outs.append(emit)
                self.buf = self.buf[idx:].lstrip() if idx > 0 else ""
                self.last_emit_ts = now
            return outs

        # Soft stale: emit up to last space
        since_emit = (now - self.last_emit_ts) * 1000
        if since_emit >= self.soft_stale_ms and self._word_count(self.buf) >= max(2, self.min_words // 2):
            idx = self.buf.rfind(" ")
            if idx > 0:
                emit = self.buf[:idx].strip()
                tail = self.buf[idx:].lstrip()
                if emit:
                    outs.append(emit)
                    self.buf = tail
                    self.last_emit_ts = now
            return outs
        return outs

    def flush_tail(self) -> Optional[str]:
        s = self.buf.strip()
        self.buf = ""
        self.last_emit_ts = time.perf_counter()
        return s if s else None

# ==========================
# Persistent TTS worker (single GPU owner)
# ==========================
import queue as _tq
from dataclasses import dataclass

@dataclass
class _TTSJob:
    text: str
    segments: Optional[List[Segment]]
    out_q: asyncio.Queue
    cancel_pred: Optional[Callable[[], bool]]
    packet_ms: int
    min_ms: int
    max_ms: int
    loop: asyncio.AbstractEventLoop
    sentinel: object

class TTSRuntime:
    def __init__(self, gen: Generator):
        self._gen = gen
        self._jobs: "_tq.Queue[Optional[_TTSJob]]" = _tq.Queue(maxsize=64)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._started = False

    def start(self):
        if not self._started:
            self._thread.start()
            self._started = True
            logger.info("TTSRuntime started (single GPU owner).")

    def stop(self):
        try:
            self._jobs.put_nowait(None)
        except Exception:
            pass
        if self._started:
            self._thread.join(timeout=2.0)
            self._started = False

    async def stream(self, text: str, segments: Optional[List[Segment]] = None,
                     cancel_predicate: Optional[Callable[[], bool]] = None):
        if not text:
            return
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[bytes|object] = asyncio.Queue(maxsize=64)
        sentinel = object()
        job = _TTSJob(
            text=text, segments=segments, out_q=out_q,
            cancel_pred=cancel_predicate,
            packet_ms=_PACKET_MS, min_ms=_MIN_PACKET_MS, max_ms=_MAX_PACKET_MS,
            loop=loop, sentinel=sentinel
        )
        # hand the job to the worker thread
        await loop.run_in_executor(None, lambda: self._jobs.put(job))

        # consume packets until sentinel
        while True:
            item = await out_q.get()
            if item is sentinel:
                break
            yield item

    def _worker(self):
        while True:
            job = self._jobs.get()
            if job is None:
                break
            try:
                sr = self._gen.sample_rate
                target_packet = int(sr * job.packet_ms / 1000)
                min_packet    = int(sr * job.min_ms    / 1000)
                max_packet    = int(sr * job.max_ms    / 1000)

                buf: List[np.ndarray] = []
                buf_samples = 0
                ema_rms: Optional[float] = None

                def _emit(x: np.ndarray):
                    nonlocal ema_rms
                    if _USE_EMA_LEVELING:
                        rms = float(np.sqrt(np.mean(np.square(x), dtype=np.float32)) + _EPS)
                        ema_rms = _ema_level(rms, ema_rms)
                        if ema_rms > _EPS:
                            gain = float(np.clip(_TARGET_RMS / ema_rms, 0.5, 2.0))
                            x = np.clip(x * gain, -1.0, 1.0)
                    if _FADE_MS > 0:
                        _apply_optional_fades(x, sr, _FADE_MS)
                    wav = _wav_from_f32(x, sr)
                    if len(wav) > MIN_WAV_BYTES:
                        fut = asyncio.run_coroutine_threadsafe(job.out_q.put(wav), job.loop)
                        fut.result()

                max_ms = _estimate_max_ms(job.text)
                max_ms = max(1500, min(max_ms, 120_000))

                # All TTS generation happens in this thread (single GPU owner)
                for chunk in self._gen.generate_stream(
                    text=job.text,
                    speaker=SPEAKER,
                    context=job.segments if job.segments is not None else CONTEXT_SEGMENTS,
                    max_audio_length_ms=max_ms,
                    temperature=TEMPERATURE,
                    topk=TOPK,
                    on_chunk_generated=None,
                ):
                    if job.cancel_pred and job.cancel_pred():
                        break
                    if not isinstance(chunk, torch.Tensor) or chunk.numel() == 0:
                        continue
                    x = torch.nan_to_num(chunk).detach().cpu().float().numpy()
                    if x.size == 0:
                        continue

                    buf.append(x)
                    buf_samples += x.shape[0]

                    if buf_samples >= target_packet or buf_samples >= max_packet:
                        packet = np.concatenate(buf, dtype=np.float32) if len(buf) > 1 else buf[0]
                        buf.clear(); buf_samples = 0
                        start = 0; plen = packet.shape[0]
                        while (plen - start) > 0:
                            take = min(target_packet, plen - start)
                            if take < min_packet and (plen - start) > min_packet:
                                take = min_packet
                            sub = packet[start:start+take].copy()
                            start += take
                            _emit(sub)

                if buf_samples > 0:
                    packet = np.concatenate(buf, dtype=np.float32) if len(buf) > 1 else buf[0]
                    buf.clear()
                    _emit(packet)

            except Exception:
                logger.exception("TTSRuntime worker error")
            finally:
                try:
                    fut = asyncio.run_coroutine_threadsafe(job.out_q.put(job.sentinel), job.loop)
                    fut.result()
                except Exception:
                    pass

# Global TTS runtime
_tts_runtime = TTSRuntime(tts_generator)

# ==========================
# App shared state
# ==========================
class AppState:
    shared_index: Optional[EnhancedVectorIndex] = None
    store_json: Optional[StoreJSON] = None
    session_store: Optional[SessionStore] = None

state = AppState()

# ==========================
# Helpers / utilities
# ==========================
TURN_TIMEOUT_SEC = 60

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
        return b""

# ==========================
# RAG index bootstrap
# ==========================
def build_shared_index() -> EnhancedVectorIndex:
    logger.info("Starting to build shared RAG index...")
    index = EnhancedVectorIndex(MODEL_EMBED)
    root_dir = _os.path.dirname(_os.path.abspath(__file__))
    product_json_path = _os.path.join(root_dir, "..", "product.json")

    if not _os.path.exists(product_json_path):
        logger.error("product.json not found; using built-in demo dataset")
        product_docs = create_comprehensive_knowledge_base()
    else:
        logger.info(f"Loading RAG docs from {product_json_path}")
        product_docs = load_product_docs_from_json(product_json_path)

    if not product_docs:
        raise RuntimeError("No product documents found for RAG index.")

    index.add_product_docs(product_docs)
    index.build()
    logger.info("Shared RAG index ready with %d documents.", len(product_docs))
    return index

def load_store_json() -> StoreJSON:
    root_dir = _os.path.dirname(_os.path.abspath(__file__))
    product_json_path = _os.path.join(root_dir, "..", "product.json")
    if not _os.path.exists(product_json_path):
        raise FileNotFoundError(f"product.json not found at {product_json_path}")
    with open(product_json_path, "r", encoding="utf-8") as f:
        store_data: StoreJSON = json.load(f)
    logger.info("Loaded %d products from JSON.", len(store_data.get("products", [])))
    return store_data

class SessionPipelines(TypedDict):
    rag_pipeline: EnhancedPipeline
    canvas_agent: CanvasAgent

def pipeline_factory() -> SessionPipelines:
    assert state.store_json is not None, "Store JSON not initialized"
    assert state.shared_index is not None, "Shared RAG index not initialized"
    rag_cache = SemanticCache()
    rag_memory = Memory()
    rag_pipeline = EnhancedPipeline(state.shared_index, rag_cache, rag_memory)

    def on_cache_update(cache: Dict[str, Any]):
        logger.debug("CanvasAgent cache updated.")

    canvas_agent = CanvasAgent(store_json=state.store_json, on_cache_update=on_cache_update)
    return {"rag_pipeline": rag_pipeline, "canvas_agent": canvas_agent}

@app.on_event("startup")
async def on_startup():
    state.shared_index = build_shared_index()
    state.store_json = load_store_json()
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)
    _tts_runtime.start()
    for seg in CONTEXT_SEGMENTS:
        logger.info("context_segment_loaded speaker=%s len=%d", getattr(seg, "speaker", None), len(seg.audio))

@app.on_event("shutdown")
async def on_shutdown():
    _tts_runtime.stop()

# ==========================
# Health & Sessions
# ==========================
@app.get("/healthz", response_model=HealthResponse)
async def healthz(): return HealthResponse()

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

# ==========================
# Text chat (non-streaming JSON)
# ==========================
@app.post("/chat")
async def chat(req: ChatRequest, x_session_id: Optional[str] = Header(None)):
    assert state.session_store is not None
    _require_session(x_session_id)
    session = await state.session_store.get(x_session_id)  # type: ignore[arg-type]
    if not session:
        raise HTTPException(status_code=401, detail="Invalid session")
    try:
        rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]
        canvas_agent: CanvasAgent = session.pipeline["canvas_agent"]

        loop = asyncio.get_running_loop()
        rag_result = await loop.run_in_executor(None, functools.partial(rag_pipeline.handle, req.query))
        speak_text = (rag_result.get("answer", "")).strip()

        canvas_agent.add("user", req.query)
        if speak_text:
            canvas_agent.add("assistant", speak_text)
        canvas_spec = await canvas_agent.generate()

        return JSONResponse({
            "canvas_spec": canvas_spec,
            "speak_text": speak_text,
            "rag_metadata": {
                "intent": rag_result.get("intent"),
                "category": rag_result.get("category"),
                "cached": rag_result.get("cached"),
                "tools_used": rag_result.get("tools_used"),
                "timings_ms": rag_result.get("timings_ms"),
            }
        })
    except Exception as exc:
        logger.exception("Chat endpoint error")
        raise HTTPException(status_code=500, detail=str(exc))

# ==========================
# Simple TTS debug (single WAV)
# ==========================
@app.get("/debug/tts")
async def debug_tts(text: str = "Hello from TTS"):
    async for b in _tts_runtime.stream(text, segments=CONTEXT_SEGMENTS):
        if _valid_wav(b):
            return StreamingResponse(io.BytesIO(b), media_type="audio/wav")
    return PlainTextResponse("No audio produced", status_code=500)

# ==========================
# Unused /ws/chat
# ==========================
@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_json({
        "type": "error",
        "data": "This text streaming endpoint is not supported by the CanvasAgent. Use /ws/voice."
    })
    await websocket.close(code=1008)

# ==========================
# /ws/voice — FULL E2E STREAMING
# ==========================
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

    # ---------- Worker 1: LLM + STREAMING TTS ----------
    async def llm_worker_main():
        logger.info("llm_worker.start")
        current_turn_task: asyncio.Task | None = None

        async def handle_turn(transcript: str):
            turn_id = uuid.uuid4().hex[:8]
            t_turn0 = time.perf_counter()
            _trim_messages()

            if not await send_json_safe(websocket, {"type": "user_transcript", "data": transcript}, ws_send_lock, logger):
                stop_event.set(); return

            rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]
            canvas_agent: CanvasAgent = session.pipeline["canvas_agent"]

            token_q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)   # tokens from RAG
            tts_q: asyncio.Queue[str]   = asyncio.Queue(maxsize=64)    # assembled text chunks for TTS
            STREAM_END = object()

            t_start_rag = time.perf_counter()
            ttft_ms = None
            chunks_emitted = 0
            tts_first_ms = None
            t_canvas_start = time.perf_counter()
            t_canvas_end = None

            # Canvas in parallel
            messages.append({"role": "user", "content": transcript})
            _trim_messages()
            canvas_agent.add("user", transcript)
            ui_task = asyncio.create_task(canvas_agent.generate())
            await send_json_safe(websocket, {"type": "canvas_update", "data": {"component": "Loading", "props": {}}}, ws_send_lock, logger)
            try:
                render_spec = await ui_task
                t_canvas_end = time.perf_counter()
            except Exception:
                logger.exception("CanvasAgent.generate failed")
                render_spec = None
                t_canvas_end = time.perf_counter()
                await send_json_safe(websocket, {"type": "error", "data": "canvas_agent_error"}, ws_send_lock, logger)

            component_json = {
                "component": (render_spec or {}).get("component"),
                "props": (render_spec or {}).get("props", {})
            }
            if not await send_json_safe(websocket, {"type": "canvas_update", "data": component_json}, ws_send_lock, logger):
                stop_event.set(); return

            # RAG stream callback -> tokens
            ttft_trigger = False
            def _stream_cb(tok: str) -> None:
                nonlocal ttft_ms, ttft_trigger
                if not tok: return
                try:
                    if not ttft_trigger:
                        ttft_trigger = True
                        ttft_ms = int((time.perf_counter() - t_start_rag) * 1000)
                        logger.info("RAG TTFT ms=%d", ttft_ms)
                        asyncio.run_coroutine_threadsafe(
                            send_json_safe(websocket, {"type": "metrics", "data": {"rag_ttft_ms": ttft_ms}}, ws_send_lock, logger),
                            loop,
                        )
                    asyncio.run_coroutine_threadsafe(token_q.put(tok), loop)
                except Exception:
                    pass

            rag_future = loop.run_in_executor(None, functools.partial(rag_pipeline.handle, transcript, _stream_cb))

            assembler = TimedAssembler(min_words=8, max_words=44, stale_flush_ms=500, soft_stale_ms=300)

            async def chunker_consumer():
                while True:
                    try:
                        item = await asyncio.wait_for(token_q.get(), timeout=0.6)
                    except asyncio.TimeoutError:
                        out = assembler.feed("")  # consider stale
                        for ch in out:
                            await tts_q.put(ch)
                        continue

                    if item is STREAM_END:
                        tail = assembler.flush_tail()
                        if tail:
                            await tts_q.put(tail)
                        await tts_q.put(STREAM_END)
                        return

                    for ch in assembler.feed(item):
                        await tts_q.put(ch)

            async def tts_sender():
                nonlocal chunks_emitted, tts_first_ms
                while True:
                    ch = await tts_q.get()
                    if ch is STREAM_END:
                        break
                    if cancel_tts_event.is_set() or stop_event.is_set():
                        break
                    try:
                        tts_active.set()
                        t0 = time.perf_counter()
                        first_packet = True
                        async with aclosing(
                            _tts_runtime.stream(
                                ch,
                                segments=CONTEXT_SEGMENTS,
                                cancel_predicate=lambda: cancel_tts_event.is_set() or stop_event.is_set(),
                            )
                        ) as gen:
                            async for audio_bytes in gen:
                                if cancel_tts_event.is_set() or stop_event.is_set():
                                    break
                                if not audio_bytes or len(audio_bytes) <= MIN_WAV_BYTES:
                                    continue
                                if first_packet:
                                    tts_first_ms = int((time.perf_counter() - t0) * 1000)
                                    first_packet = False
                                    await send_json_safe(websocket, {"type": "metrics", "data": {"tts_first_packet_ms": tts_first_ms}}, ws_send_lock, logger)

                                ok = await send_json_safe(
                                    websocket,
                                    {"type": "audio_chunk", "data": base64.b64encode(audio_bytes).decode("utf-8")},
                                    ws_send_lock, logger
                                )
                                if not ok:
                                    return
                        chunks_emitted += 1
                        logger.info("TTS chunk_done idx=%d words=%d", chunks_emitted, len(ch.split()))
                    except Exception:
                        logger.exception("tts_stream_error")
                    finally:
                        tts_active.clear()

            chunk_task = asyncio.create_task(chunker_consumer())
            tts_task   = asyncio.create_task(tts_sender())

            speak_text = ""
            rag_result: Dict[str, Any] = {}
            try:
                rag_result = await rag_future
                speak_text = (rag_result.get("answer") or "").strip()
                if speak_text:
                    await send_json_safe(websocket, {"type": "text_chunk", "data": speak_text}, ws_send_lock, logger)
            except Exception:
                logger.exception("RAG Pipeline .handle() failed")
                await send_json_safe(websocket, {"type": "error", "data": "rag_pipeline_error"}, ws_send_lock, logger)
            finally:
                try:
                    await token_q.put(STREAM_END)
                except Exception:
                    pass

            with contextlib.suppress(asyncio.CancelledError):
                await chunk_task
            with contextlib.suppress(asyncio.CancelledError):
                await tts_task

            t_turn_ms = int((time.perf_counter() - t_turn0) * 1000)
            if speak_text:
                await send_json_safe(websocket, {"type": "assistant_transcript", "data": speak_text}, ws_send_lock, logger)

            metrics_payload = {
                "turn_id": turn_id,
                "rag_ttft_ms": ttft_ms,
                "rag_cached": rag_result.get("cached"),
                "rag_intent": rag_result.get("intent"),
                "rag_category": rag_result.get("category"),
                "rag_tools": rag_result.get("tools_used"),
                "rag_timings_ms": rag_result.get("timings_ms"),
                "canvas_ms": int(((t_canvas_end or time.perf_counter()) - t_canvas_start) * 1000),
                "tts_first_packet_ms": tts_first_ms,
                "tts_chunks": chunks_emitted,
                "turn_e2e_ms": t_turn_ms,
            }
            await send_json_safe(websocket, {"type": "metrics", "data": metrics_payload}, ws_send_lock, logger)
            await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)

            cancel_tts_event.clear()
            logger.info("turn_done id=%s e2e_ms=%d", turn_id, t_turn_ms)

        while not stop_event.is_set():
            transcript = await transcripts_q.get()
            if transcript is None:
                break
            transcript = transcript.strip()
            if not transcript:
                continue

            # barge-in
            if current_turn_task and not current_turn_task.done():
                cancel_tts_event.set()
                current_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(current_turn_task, timeout=1.0)

            current_turn_task = asyncio.create_task(handle_turn(transcript))

        logger.info("llm_worker.stop")

    # ---------- Worker 2: Event sender ----------
    async def event_sender():
        logger.info("event_sender.start")
        while not stop_event.is_set():
            evt = await events_q.get()
            if evt is None:
                break

            etype = evt.get("type")
            if etype == "recording_start":
                if tts_active.is_set():
                    logger.info("barge_in: recording_start -> cancel_tts")
                    cancel_tts_event.set()
                    await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)
                await send_json_safe(websocket, evt, ws_send_lock, logger)
                continue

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
                device="cpu",                 # STT on CPU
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
                    time.sleep(0.1)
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
