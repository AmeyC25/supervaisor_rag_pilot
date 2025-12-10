from __future__ import annotations
import os
import io
import csv

import time
import uuid
import json
import functools  # For running sync code in executor

import contextlib
from typing import Optional, Any, TypedDict
from datetime import datetime
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from faster_whisper import WhisperModel

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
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
from telemetry.event_logger import event_logger
from .utils import decode_and_resample, q_put_or_drop, send_json_safe

from .schemas import ChatRequest, SessionResponse, HealthResponse, AppState, StoreJSON
from .session_manager import SessionStore

from tts_stt.chunker import SentenceChunker

from tts_stt.kokoro_tts import KokoroStreamer

from .helpers import kokoro_readiness_check, pcm16le_to_wav_bytes

# ===== Whisper STT + semantic VAD =====
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "Systran/faster-whisper-large-v3")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float16")

if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-server")
state = AppState()
RAG_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rag-worker")
AUDIO_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio-worker")

_PRESERVE_LOGS_ON_START = os.getenv("PRESERVE_LOGS_ON_START", "false").lower() in {"1", "true", "yes"}
if not _PRESERVE_LOGS_ON_START:
    cleared = event_logger.clear_logs()
    logger.info("Cleared %d telemetry log entries on startup", cleared)
else:
    logger.info("Preserving telemetry logs on startup (PRESERVE_LOGS_ON_START=true)")

DEFAULT_STT = "whisper_semantic"


class ExponentialMovingAverage:
    """EMA with different attack/release speeds; lifted from Kyutai Unmute."""

    def __init__(self, attack_time: float, release_time: float, initial_value: float = 0.0):
        self.attack_time = attack_time
        self.release_time = release_time
        self.value = initial_value

    def update(self, *, dt: float, new_value: float) -> float:
        assert dt > 0.0, f"dt must be positive, got {dt=}"
        assert new_value >= 0.0, f"new_value must be non-negative, got {new_value=}"

        if new_value > self.value:
            alpha = 1 - np.exp(-dt / self.attack_time * np.log(2))
        else:
            alpha = 1 - np.exp(-dt / self.release_time * np.log(2))

        self.value = float((1 - alpha) * self.value + alpha * new_value)
        return self.value


class WhisperSTT:
    """Lazy-loaded Whisper STT wrapper."""

    def __init__(self, model_name: str, device: str, compute_type: str):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.model: WhisperModel | None = None
        self._lock = asyncio.Lock()

    async def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        async with self._lock:
            if self.model is not None:
                return
            logger.info("Loading Whisper model '%s' on %s", self.model_name, self.device)
            loop = asyncio.get_running_loop()

            def _load() -> WhisperModel:
                return WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )

            self.model = await loop.run_in_executor(None, _load)
            logger.info("Whisper model loaded")

    async def transcribe_wav(self, wav_bytes: bytes) -> str:
        if not wav_bytes:
            return ""
        await self.ensure_loaded()
        loop = asyncio.get_running_loop()

        def _call() -> str:
            assert self.model is not None
            with io.BytesIO(wav_bytes) as bio:
                segments, _ = self.model.transcribe(
                    bio,
                    language="en",
                    beam_size=3,
                    vad_filter=False,
                    word_timestamps=False,
                )
            return "".join(seg.text for seg in segments).strip()

        try:
            return await loop.run_in_executor(None, _call)
        except Exception:
            logger.exception("Whisper transcription failed")
            return ""


WHISPER_STT = WhisperSTT(WHISPER_MODEL_NAME, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE)


class SemanticVAD:
    """
    Lightweight semantic VAD that blends energy + short Whisper transcriptions
    to avoid cutting users off mid-sentence.
    """

    def __init__(
        self,
        stt: WhisperSTT,
        sample_rate: int = 16000,
        start_rms: float = 0.006,
        silence_rms: float = 0.003,
        base_pause_sec: float = 0.6,
        semantic_pause_sec: float = 0.9,
        max_utterance_sec: float = 12.0,
        semantic_retry_sec: float = 0.75,
        min_words: int = 3,
    ):
        self.stt = stt
        self.sample_rate = sample_rate
        self.start_rms = start_rms
        self.silence_rms = silence_rms
        self.base_pause_sec = base_pause_sec
        self.semantic_pause_sec = semantic_pause_sec
        self.max_utterance_sec = max_utterance_sec
        self.semantic_retry_sec = semantic_retry_sec
        self.min_words = min_words

        self.energy_ema = ExponentialMovingAverage(attack_time=0.05, release_time=0.1, initial_value=0.0)
        self.reset_state()

    def reset_state(self) -> None:
        self.active = False
        self.buffer = bytearray()
        self.started_at: float | None = None
        self.last_voice_at: float | None = None
        self.last_semantic_eval: float = 0.0
        self.cached_partial: str = ""

    def _chunk_dt(self, pcm_chunk: bytes) -> float:
        # 2 bytes per sample for pcm16le
        return max(1e-3, len(pcm_chunk) / (2 * self.sample_rate))

    async def feed(self, pcm_chunk: bytes) -> list[dict[str, Any]]:
        """Feed PCM16LE audio and return events."""
        if not pcm_chunk:
            return []

        now = time.perf_counter()
        samples = np.frombuffer(pcm_chunk, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0
        smooth_rms = self.energy_ema.update(dt=self._chunk_dt(pcm_chunk), new_value=rms)

        events: list[dict[str, Any]] = []

        if not self.active and smooth_rms >= self.start_rms:
            self.active = True
            self.started_at = now
            self.last_voice_at = now
            self.buffer.extend(pcm_chunk)
            events.append({"type": "recording_start"})
            return events

        if not self.active:
            return events

        self.buffer.extend(pcm_chunk)
        if smooth_rms >= self.silence_rms:
            self.last_voice_at = now

        silence_for = (now - (self.last_voice_at or self.started_at or now))
        utterance_len = (now - (self.started_at or now))

        # Opportunistic partial to drive UI
        if utterance_len > 0.9 and (now - self.last_semantic_eval) > self.semantic_retry_sec:
            partial = await self._transcribe_current()
            if partial and partial != self.cached_partial:
                self.cached_partial = partial
                events.append({"type": "realtime_transcript", "data": partial})
            self.last_semantic_eval = now

        should_force = utterance_len >= self.max_utterance_sec
        ready_for_stop = silence_for >= self.base_pause_sec or should_force
        semantic_window = silence_for >= self.semantic_pause_sec or should_force

        if ready_for_stop and semantic_window:
            stop_events = await self._finalize(now, silence_for)
            events.extend(stop_events)

        return events

    async def _transcribe_current(self) -> str:
        wav_bytes = pcm16le_to_wav_bytes(bytes(self.buffer), sample_rate=self.sample_rate, channels=1)
        return await self.stt.transcribe_wav(wav_bytes)

    async def _finalize(self, now: float, silence_for: float) -> list[dict[str, Any]]:
        if not self.buffer:
            self.reset_state()
            return []

        wav_bytes = pcm16le_to_wav_bytes(bytes(self.buffer), sample_rate=self.sample_rate, channels=1)
        transcription_start_at = self.started_at
        transcript_text = await self.stt.transcribe_wav(wav_bytes)
        transcription_done_at = time.perf_counter()

        words = transcript_text.split()
        ends_sentence = transcript_text.rstrip().endswith((".", "?", "!"))
        utterance_len = (now - (self.started_at or now))

        logger.info(
            "semantic_vad.finalize len_ms=%d silence_ms=%d words=%d",
            int(utterance_len * 1000),
            int(silence_for * 1000),
            len(words),
        )

        # Semantic guard: if utterance looks incomplete and silence is short, keep listening.
        if (
            not ends_sentence
            and len(words) < max(self.min_words, 2)
            and silence_for < self.semantic_pause_sec * 1.2
            and utterance_len < self.max_utterance_sec
        ):
            return []

        self.reset_state()
        return [
            {
                "type": "recording_stop",
                "wav_bytes": wav_bytes,
                "text": transcript_text.strip(),
                "transcription_done_at": transcription_done_at,
                "transcription_start_at": transcription_start_at,
            }
        ]
@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # NEW: Load RAG index
    state.shared_index = build_shared_index()

    # Load store JSON for CanvasAgent
    state.store_json = load_store_json()

    # Session store will now create sessions with BOTH pipelines
    state.session_store = SessionStore(shared_pipeline_factory=pipeline_factory)

    # Optionally preload STT backend
    try:
        await WHISPER_STT.ensure_loaded()
    except Exception:
        logger.exception("STT preload failed; will lazy-load on first use.")

    asyncio.get_running_loop().call_later(0.1, kokoro_readiness_check)

    yield

    # Cleanup
    state.shared_index = None
    state.store_json = None
    state.session_store = None
    with contextlib.suppress(Exception):
        RAG_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    with contextlib.suppress(Exception):
        AUDIO_EXECUTOR.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------
# App + logging
# ------------------------------------------------------------------
app = FastAPI(title="Store Agent", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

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
    # include backend availability
    return HealthResponse()

@app.post("/sessions", response_model=SessionResponse)
async def create_session():
    assert state.session_store is not None
    session_id = await state.session_store.create()
    event_logger.log_session_start(session_id, {"endpoint": "rest"})
    return SessionResponse(session_id=session_id)

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    assert state.session_store is not None
    deleted = await state.session_store.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    event_logger.log_session_end(session_id, {"endpoint": "rest", "deleted": deleted})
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

    event_logger.log_transcription(
        x_session_id,
        req.query,
        {"input_type": "rest_chat"},
    )

    try:
        rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]

        # 1. Get RAG response (speech)
        loop = asyncio.get_running_loop()
        rag_result = await loop.run_in_executor(
            RAG_EXECUTOR, functools.partial(rag_pipeline.handle, req.query, session_id=x_session_id)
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
            },
        }
        event_logger.log_event(
            x_session_id,
            "api_response",
            "chat_response",
            payload={
                "input_query": req.query,
                "answer": speak_text,
                "metadata": combined_response["rag_metadata"],
            },
        )
        return JSONResponse(combined_response)
    except Exception as exc:
        logger.exception("Chat endpoint error")
        raise HTTPException(status_code=500, detail=str(exc))


def _serialize_payload_for_export(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, (dict, list)):
        try:
            return json.dumps(payload, ensure_ascii=False)
        except TypeError:
            return str(payload)
    return str(payload)


@app.get("/logs")
async def list_logs(
    session_id: Optional[str] = None,
    event_type: Optional[str] = None,
    stage: Optional[str] = None,
    limit: int = 200,
    offset: int = 0,
    clear: bool = False,
):
    """
    Inspect structured telemetry logs or clear them entirely by passing clear=true.
    """
    if clear:
        deleted = event_logger.clear_logs()
        return {"cleared": deleted}
    safe_limit = max(1, min(limit, 1000))
    safe_offset = max(0, offset)
    logs = event_logger.get_logs(
        limit=safe_limit,
        offset=safe_offset,
        session_id=session_id,
        event_type=event_type,
        stage=stage,
    )
    return {
        "logs": logs,
        "limit": safe_limit,
        "offset": safe_offset,
    }


@app.get("/logs/download")
async def download_logs(
    format: str = "db",
    session_id: Optional[str] = None,
    event_type: Optional[str] = None,
    stage: Optional[str] = None,
    limit: int = 10000,
    offset: int = 0,
):
    """
    Download the telemetry logs as a SQLite DB (default), CSV, or Excel (XLSX) file.
    """
    fmt = (format or "db").lower()
    if fmt == "db":
        db_path = event_logger.db_file_path()
        if not os.path.exists(db_path):
            raise HTTPException(status_code=404, detail="Log database not initialized")
        filename = os.path.basename(db_path)
        return FileResponse(db_path, media_type="application/x-sqlite3", filename=filename)

    safe_limit = max(1, min(limit, 50000))
    safe_offset = max(0, offset)
    logs = event_logger.get_logs(
        limit=safe_limit,
        offset=safe_offset,
        session_id=session_id,
        event_type=event_type,
        stage=stage,
        ascending=True,
    )
    headers = ["id", "timestamp", "session_id", "event_type", "stage", "detail", "payload"]
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    if fmt == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(headers)
        for log_entry in logs:
            writer.writerow(
                [
                    log_entry.get("id"),
                    log_entry.get("timestamp"),
                    log_entry.get("session_id"),
                    log_entry.get("event_type"),
                    log_entry.get("stage"),
                    log_entry.get("detail"),
                    _serialize_payload_for_export(log_entry.get("payload")),
                ]
            )
        data = io.BytesIO(output.getvalue().encode("utf-8"))
        data.seek(0)
        filename = f"interaction_logs_{timestamp}.csv"
        return StreamingResponse(
            data,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    if fmt in {"xlsx", "excel"}:
        try:
            from openpyxl import Workbook  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise HTTPException(status_code=500, detail="Excel export requires openpyxl") from exc
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Logs"
        sheet.append(headers)
        for log_entry in logs:
            sheet.append(
                [
                    log_entry.get("id"),
                    log_entry.get("timestamp"),
                    log_entry.get("session_id"),
                    log_entry.get("event_type"),
                    log_entry.get("stage"),
                    log_entry.get("detail"),
                    _serialize_payload_for_export(log_entry.get("payload")),
                ]
            )
        buffer = io.BytesIO()
        workbook.save(buffer)
        buffer.seek(0)
        filename = f"interaction_logs_{timestamp}.xlsx"
        return StreamingResponse(
            buffer,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    raise HTTPException(status_code=400, detail="Unsupported format. Use db, csv, or xlsx.")


# ===================== UPDATED WEBSOCKET ENDPOINT =====================
@app.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    """
    Unified voice+chat socket with semantic VAD + Whisper STT.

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

    # ---- Fixed STT backend (Whisper + semantic VAD) ----
    stt_backend = DEFAULT_STT
    try:
        await WHISPER_STT.ensure_loaded()
    except Exception:
        logger.exception("Whisper ensure_loaded failed; continuing...")

    event_logger.log_event(
        session_id,
        "api_request",
        "voice_ws_connect",
        payload={"stt_backend": stt_backend},
    )

    # ---- Per-connection state ----
    messages = [{"role": "system", "content": "CanvasAgent session"}]
    ws_send_lock = asyncio.Lock()
    transcripts_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=4)   # user utterances + metadata
    events_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)     # VAD/recorder events
    cancel_tts_event = asyncio.Event()                             # UI-only signal to cancel ongoing TTS/audio
    stop_event = asyncio.Event()
    tts_active = asyncio.Event()
    current_ks: Optional[KokoroStreamer] = None
    last_transcription_start_ts: Optional[float] = None
    semantic_vad = SemanticVAD(WHISPER_STT)

    # Interruption generation token + lock + current turn task
    generation = 0
    gen_lock = asyncio.Lock()
    current_turn_task: asyncio.Task | None = None

    async def bump_generation(reason: str):
        """Invalidate all in-flight streams & cancel current turn."""
        nonlocal generation, current_turn_task, current_ks
        async with gen_lock:
            generation += 1
            logger.info("barge_in: bump_generation -> %s (gen=%d)", reason, generation)
            cancel_tts_event.set()
            if current_ks:
                with contextlib.suppress(Exception):
                    current_ks.cancel()
            if current_turn_task and not current_turn_task.done():
                current_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
                    await asyncio.wait_for(current_turn_task, timeout=1.0)
            # inform client to stop audio immediately
            await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)
            cancel_tts_event.clear()  # clear signal; next turn will set again if needed

    utterance_audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)

    rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]

    def _trim_messages(max_len: int = 40) -> None:
        nonlocal messages
        if len(messages) > max_len:
            del messages[:-max_len]

    # ---------- Worker 1: LLM (RAG + TTS streaming) ----------
    async def llm_worker_main():
        logger.info("llm_worker.start")

        async def handle_turn(
            user_text: str,
            wav_bytes: bytes | None,
            transcription_done_at: float | None = None,
            transcription_start_at: float | None = None,
        ):
            nonlocal generation
            # capture generation for this turn
            async with gen_lock:
                my_gen = generation

            def is_stale() -> bool:
                # local helper to drop late chunks if barge-in happened
                return (my_gen != generation) or stop_event.is_set()

            # fast exit if already stale
            if is_stale():
                return

            turn_id = uuid.uuid4().hex[:8]
            t0 = time.perf_counter()
            _trim_messages()
            messages.append({"role": "user", "content": user_text})
            _trim_messages()

            token_q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)
            STREAM_END = object()

            ttft_ms: Optional[int] = None
            first_audio_ms: Optional[int] = None
            first_audio_since_transcription_ms: Optional[int] = None
            ttft_trigger = False
            first_audio_trigger = False
            audio_seen = False
            ks = KokoroStreamer(
                stream_callback=lambda pkt: loop.call_soon_threadsafe(
                    asyncio.create_task,
                    send_json_safe(
                        websocket,
                        {"type": "audio_chunk", "data": pkt["audio"]},
                        ws_send_lock,
                        logger,
                    ),
                ),
                voice="af_heart",
                lang_code="a",
                min_chars=120,
                max_wait_ms=350,
                chunk_bytes_sz=24_000,
                label=f"turn.{turn_id}",
                transcription_start_ts=transcription_start_at or transcription_done_at,
                on_first_audio=lambda ts: _mark_first_audio(ts),
                on_ttfa_ms=lambda ms: logger.info("metrics.kokoro_ttfa_ms turn_id=%s kokoro_ttfa_ms=%.1f", turn_id, ms),
                on_tta_from_transcription_ms=lambda ms: logger.info(
                    "metrics.kokoro_tta_from_transcription_ms turn_id=%s tta_ms=%.1f", turn_id, ms
                ),
            )
            current_ks = ks

            def _mark_first_audio(now: float) -> None:
                """Record first-audio timing and emit metrics."""
                nonlocal first_audio_ms, first_audio_since_transcription_ms, first_audio_trigger, audio_seen
                if first_audio_trigger:
                    return
                first_audio_trigger = True
                audio_seen = True
                first_audio_ms = int((now - t0) * 1000)
                if transcription_done_at is not None:
                    first_audio_since_transcription_ms = int((now - transcription_done_at) * 1000)
                    logger.info(
                        "metrics.first_audio_since_transcription_ms turn_id=%s latency_ms=%d",
                        turn_id,
                        first_audio_since_transcription_ms,
                    )
                logger.info("metrics.first_audio_ms turn_id=%s=%d", turn_id, first_audio_ms)
                tts_active.set()

            # stream callback from RAG pipeline
            def _stream_cb(evt: Any) -> None:
                nonlocal ttft_ms, ttft_trigger, audio_seen
                if is_stale():
                    return  # discard late output
                try:
                    if isinstance(evt, dict) and "audio" in evt:
                        if cancel_tts_event.is_set() or is_stale():
                            return
                        try:
                            ks.cancel()
                        except Exception:
                            pass
                        _mark_first_audio(time.perf_counter())
                        b64 = evt["audio"]
                        loop.call_soon_threadsafe(
                            asyncio.create_task,
                            send_json_safe(
                                websocket,
                                {"type": "audio_chunk", "data": b64},
                                ws_send_lock,
                                logger,
                            ),
                        )
                        return

                    if isinstance(evt, str):
                        if not ttft_trigger:
                            ttft_trigger = True
                            ttft_ms = int((time.perf_counter() - t0) * 1000)
                            logger.info("metrics.ttft_ms turn_id=%s ttft=%d", turn_id, ttft_ms)
                        # push token; consumer will chunk
                        if not is_stale():
                            loop.call_soon_threadsafe(token_q.put_nowait, evt)
                        try:
                            ks.feed_text(evt)
                            ks.maybe_time_flush()
                        except Exception:
                            logger.exception("kokoro_streamer.feed_text failed")
                except Exception as e:
                    logger.warning("stream_cb.error turn_id=%s err=%s", turn_id, e)

            # token consumer -> text_delta
            chunker = SentenceChunker(min_chunk_words=1, max_chunk_words=15)

            async def chunker_consumer():
                buf: list[str] = []
                while True:
                    item = await token_q.get()
                    if item is STREAM_END:
                        if is_stale():
                            return
                        tail = chunker.flush_unterminated().strip()
                        if tail:
                            await send_json_safe(
                                websocket,
                                {"type": "text_delta", "data": tail},
                                ws_send_lock,
                                logger,
                            )
                        return
                    buf.append(item)
                    delta = "".join(buf)
                    buf.clear()
                    for ch in chunker.feed(delta):
                        if not ch or not ch.strip():
                            continue
                        if is_stale():
                            return
                        ok = await send_json_safe(
                            websocket,
                            {"type": "text_delta", "data": ch.strip()},
                            ws_send_lock,
                            logger,
                        )
                        if not ok:
                            return

            chunk_task = asyncio.create_task(chunker_consumer())

            speak_text = ""
            completed_normally = False

            try:
                # Kick RAG work
                await send_json_safe(
                    websocket,
                    {"type": "canvas_update", "data": {"component": "Loading", "props": {}}},
                    ws_send_lock,
                    logger,
                )
                rag_result = await loop.run_in_executor(
                    RAG_EXECUTOR,
                    functools.partial(
                        rag_pipeline.handle,
                        user_text,
                        _stream_cb,
                        session_id=session_id,
                    ),
                )

                if is_stale():
                    return

                speak_text = (rag_result.get("answer") or "").strip()
                render_spec = (rag_result.get("canvas_spec") or "")
                component_json = {
                    "component": (render_spec or {}).get("component"),
                    "props": (render_spec or {}).get("props", {}),
                }
                if not await send_json_safe(
                    websocket,
                    {"type": "canvas_update", "data": component_json},
                    ws_send_lock,
                    logger,
                ):
                    stop_event.set()
                    return

                # Emit full text once (helps UI)
                if speak_text and not is_stale():
                    await send_json_safe(
                        websocket,
                        {"type": "text_chunk", "data": speak_text},
                        ws_send_lock,
                        logger,
                    )

                completed_normally = True

            except asyncio.CancelledError:
                # interrupted mid-turn -> no final messages
                logger.info("turn_cancelled turn_id=%s", turn_id)
                return
            except Exception:
                logger.exception("RAG pipeline failed")
                await send_json_safe(
                    websocket,
                    {"type": "error", "data": "rag_pipeline_error"},
                    ws_send_lock,
                    logger,
                )
            finally:
                with contextlib.suppress(Exception):
                    await token_q.put(STREAM_END)
                with contextlib.suppress(Exception):
                    await chunk_task
                with contextlib.suppress(Exception):
                    ks.flush()
                current_ks = None

                tts_active.clear()

                # Only send final markers if we weren't barged in
                if completed_normally and not is_stale():
                    if speak_text:
                        await send_json_safe(
                            websocket,
                            {"type": "assistant_transcript", "data": speak_text},
                            ws_send_lock,
                            logger,
                        )
                    await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)

                total_ms = int((time.perf_counter() - t0) * 1000)
                logger.info("turn_done turn_id=%s total_ms=%d stale=%s", turn_id, total_ms, is_stale())

        # consume transcripts
        while not stop_event.is_set():
            transcript_item = await transcripts_q.get()
            if transcript_item is None:
                break

            transcription_done_at = None
            transcription_start_at = None
            if isinstance(transcript_item, dict):
                transcript = (transcript_item.get("text") or "").strip()
                transcription_done_at = transcript_item.get("transcription_done_at")
                transcription_start_at = transcript_item.get("transcription_start_at")
            else:
                transcript = str(transcript_item).strip()

            if not transcript:
                continue

            # pair audio if present (optional)
            try:
                wav_bytes = await asyncio.wait_for(utterance_audio_q.get(), timeout=0.8)
            except asyncio.TimeoutError:
                wav_bytes = b""

            # hard barge-in before starting new turn
            await bump_generation("new_transcript")

            # start new turn
            nonlocal current_turn_task
            current_turn_task = asyncio.create_task(
                handle_turn(transcript, wav_bytes, transcription_done_at, transcription_start_at)
            )

        logger.info("llm_worker.stop")

    # ---------- Worker 2: Event sender ----------
    async def event_sender():
        logger.info("event_sender.start")
        while not stop_event.is_set():
            evt = await events_q.get()
            if evt is None:
                break
            if not await send_json_safe(websocket, evt, ws_send_lock, logger):
                stop_event.set()
                break
        logger.info("event_sender.stop")

    # ---------- Main receive loop ----------
    try:
        llm_task = asyncio.create_task(llm_worker_main())
        event_task = asyncio.create_task(event_sender())

        # Initial notify of chosen STT
        await send_json_safe(websocket, {"type": "stt_selected", "value": stt_backend}, ws_send_lock, logger)

        while not stop_event.is_set():
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"receive_error: {e}")
                break

            if message["type"] == "websocket.disconnect":
                break

            if message["type"] == "websocket.receive":
                # TEXT control
                if "text" in message and message["text"]:
                    try:
                        payload = json.loads(message["text"])
                    except json.JSONDecodeError:
                        continue

                    pkt_type = payload.get("type")

                    if pkt_type == "text_query":
                        text = (payload.get("text") or "").strip()
                        if text:
                            # barge-in for text as well
                            event_logger.log_transcription(
                                session_id,
                                text,
                                {"input_type": "websocket_text"},
                            )
                            await bump_generation("text_query")
                            with contextlib.suppress(asyncio.QueueFull):
                                transcripts_q.put_nowait(
                                    {
                                        "text": text,
                                        "transcription_done_at": None,
                                        "transcription_start_at": None,
                                    }
                                )
                            with contextlib.suppress(Exception):
                                await utterance_audio_q.put(b"")
                        continue

                    if pkt_type == "context":
                        # unchanged
                        text = (payload.get("text") or "").strip()
                        if text:
                            try:
                                from rag_pipeline.semantic import classify_category_nlp
                                last_cat = rag_pipeline.memory.get_last_user_category()
                                category, conf, metrics = classify_category_nlp(
                                    text,
                                    rag_pipeline.memory,
                                    last_cat,
                                )
                                cat_key = rag_pipeline._category_for_memory(category)
                                rag_pipeline.memory.append_user(cat_key, text, None)
                            except Exception:
                                logger.exception("context_only append failed")
                        continue

                    if pkt_type == "cancel_tts":
                        await bump_generation("client_cancel")
                        continue

                    continue  # unknown text pkt

                # BINARY audio
                if "bytes" not in message or message["bytes"] is None:
                    continue
                raw = message["bytes"]
                if len(raw) < 4:
                    continue

                md_len = int.from_bytes(raw[:4], "little", signed=False)
                if md_len > len(raw) - 4:
                    continue

                meta_json = raw[4 : 4 + md_len].decode("utf-8", errors="ignore") if md_len else ""
                chunk = raw[4 + md_len :]

                try:
                    metadata = json.loads(meta_json) if meta_json else {}
                except json.JSONDecodeError:
                    metadata = {}

                sample_rate = int(metadata.get("sampleRate", 16000))
                if sample_rate != 16000:
                    try:
                        chunk = await loop.run_in_executor(
                            AUDIO_EXECUTOR,
                            functools.partial(decode_and_resample, chunk, sample_rate),
                        )
                    except Exception:
                        logger.exception("audio_resample_failed")
                        chunk = b""
                if not chunk:
                    continue

                semantic_events = await semantic_vad.feed(chunk)
                for evt in semantic_events:
                    etype = evt.get("type")

                    if etype == "recording_start":
                        await bump_generation("recording_start")
                        last_transcription_start_ts = time.perf_counter()
                        await q_put_or_drop(events_q, {"type": "recording_start"}, "events", logger)
                        continue

                    if etype == "realtime_transcript":
                        await q_put_or_drop(
                            events_q,
                            {"type": "realtime_transcript", "data": (evt.get("data") or "").strip()},
                            "events",
                            logger,
                        )
                        continue

                    if etype == "recording_stop":
                        wav_bytes = evt.get("wav_bytes") or b""
                        transcript_text = (evt.get("text") or "").strip()
                        transcription_done_at = evt.get("transcription_done_at")
                        transcription_start_at = evt.get("transcription_start_at") or last_transcription_start_ts

                        await q_put_or_drop(
                            events_q,
                            {"type": "recording_stop", "transcript": transcript_text},
                            "events",
                            logger,
                        )

                        if wav_bytes:
                            await q_put_or_drop(utterance_audio_q, wav_bytes, "utterance_audio", logger)

                        if transcript_text:
                            event_logger.log_transcription(
                                session_id,
                                transcript_text,
                                {
                                    "input_type": "voice",
                                    "stt_backend": stt_backend,
                                },
                            )
                            await q_put_or_drop(
                                transcripts_q,
                                {
                                    "text": transcript_text,
                                    "transcription_done_at": transcription_done_at,
                                    "transcription_start_at": transcription_start_at,
                                },
                                "transcripts",
                                logger,
                            )
                            await q_put_or_drop(
                                events_q,
                                {"type": "fullSentence", "data": transcript_text},
                                "events",
                                logger,
                            )
                        continue

                    await q_put_or_drop(events_q, evt, "events", logger)

    finally:
        event_logger.log_event(
            session_id,
            "api_request",
            "voice_ws_disconnect",
            payload={"stt_backend": stt_backend},
        )
        stop_event.set()
        cancel_tts_event.set()
        for q in (transcripts_q, events_q):
            with contextlib.suppress(Exception):
                q.put_nowait(None)

        for t in [locals().get("llm_task"), locals().get("event_task")]:
            if t:
                t.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(
                *[t for t in [locals().get("llm_task"), locals().get("event_task")] if t],
                return_exceptions=True,
            )

        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(Exception):
                await websocket.close(code=1000)
        logger.info("voice_ws.cleaned_up")  
