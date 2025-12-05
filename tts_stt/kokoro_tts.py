# tts_stt/kokoro_tts.py
from __future__ import annotations
import base64, logging, threading, traceback, re, time, concurrent.futures
from typing import Optional, List, Callable
import numpy as np
import io, wave

# optional torch import (Kokoro yields torch.Tensor)
try:
    import torch
    _TorchTensor = torch.Tensor
except Exception:
    torch = None
    class _TorchTensor:  # sentinel
        pass

# Kokoro import
try:
    from kokoro import KPipeline as _KokoroPipeline
except Exception:
    _KokoroPipeline = None
    logging.getLogger(__name__).exception("kokoro import failed; TTS fallback disabled")

LOG = logging.getLogger("kokoro")

# -------- module state --------
_STATE = {
    "pipe": None,           # KPipeline instance
    "lock": threading.Lock(),
    "lang_code": "a",
    "voice": "af_kore",
}
_STREAM_EXECUTOR: Optional[concurrent.futures.Executor] = concurrent.futures.ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="kokoro-stream",
)

def kokoro_init(*, lang_code: str = "a", voice: str = "af_kore") -> bool:
    """Idempotent init with desired defaults."""
    if _KokoroPipeline is None:
        LOG.error("Kokoro import failed; pip install kokoro-tts")
        return False
    if _STATE["pipe"] is None:
        with _STATE["lock"]:
            if _STATE["pipe"] is None:
                try:
                    _STATE["pipe"] = _KokoroPipeline(lang_code=lang_code)
                    _STATE["lang_code"] = lang_code
                    LOG.info("Kokoro initialised (lang_code=%s)", lang_code)
                except Exception:
                    LOG.error("Kokoro init failed:\n%s", traceback.format_exc())
                    return False
    _STATE["voice"] = voice or _STATE["voice"]
    _STATE["lang_code"] = lang_code or _STATE["lang_code"]
    return True

def _ensure_pipe(lang_code: Optional[str] = None):
    if _KokoroPipeline is None:
        return None
    if _STATE["pipe"] is None:
        kokoro_init(lang_code=lang_code or _STATE["lang_code"], voice=_STATE["voice"])
    return _STATE["pipe"]

# ---------- low-level helpers ----------
def _to_f32_np(audio):
    if isinstance(audio, _TorchTensor):
        a = audio.detach().cpu()
        if torch is not None and a.dtype != torch.float32:
            a = a.float()
        a_np = a.numpy()
    elif isinstance(audio, np.ndarray):
        a_np = audio.astype(np.float32, copy=False)
    else:
        return None
    if a_np.ndim > 1:
        a_np = a_np.reshape(-1)
    return a_np

def _float32_to_pcm16le_bytes(audio_f32: np.ndarray) -> bytes:
    a = np.clip(audio_f32, -1.0, 1.0).astype(np.float32, copy=False)
    pcm = (a * 32767.0).astype("<i2", copy=False)
    return pcm.tobytes()

def _wav_wrap(pcm16: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()

# ---------- public one-shot API ----------
def kokoro_tts_wav_bytes(text: str, voice: str | None = None, lang_code: str | None = None) -> bytes:
    """
    Synthesize to 24kHz mono WAV bytes. Returns b"" on failure.
    """
    if not text or not text.strip():
        LOG.warning("kokoro_tts called with empty text")
        return b""
    pipe = _ensure_pipe(lang_code=lang_code)
    if pipe is None:
        LOG.error("kokoro_tts aborted: pipeline unavailable")
        return b""

    voice = voice or _STATE["voice"]
    lang = (lang_code or _STATE["lang_code"])[:1]
    try:
        segs: List[np.ndarray] = []
        for i, (_gs, _ps, audio) in enumerate(pipe(text, voice=voice, speed=1, split_pattern=r"\n+")):
            a_np = _to_f32_np(audio)
            if a_np is None:
                LOG.error("kokoro seg %d unsupported type: %s", i, type(audio))
                continue
            if a_np.size:
                segs.append(a_np)
        if not segs:
            LOG.error("kokoro: no segments produced (voice=%s, lang=%s)", voice, lang)
            return b""
        audio_f32 = np.concatenate(segs, axis=0)
        pcm = _float32_to_pcm16le_bytes(audio_f32)
        wav = _wav_wrap(pcm, sample_rate=24000, channels=1)
        LOG.info("kokoro: generated audio len=%.2fs bytes=%d", len(audio_f32)/24000.0, len(wav))
        return wav
    except Exception:
        LOG.error("kokoro generation failed:\n%s", traceback.format_exc())
        return b""

def chunk_bytes(b: bytes, sz: int = 48_000) -> list[bytes]:
    return [b[i:i+sz] for i in range(0, len(b), sz)]

def _wav_to_pcm(wav: bytes) -> tuple[bytes, int]:
    """Extract raw PCM bytes and sample rate from WAV bytes."""
    with wave.open(io.BytesIO(wav), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        if sampwidth != 2:
            raise ValueError("Unsupported sample width")
        frames = wf.readframes(wf.getnframes())
    # Downmix simple stereo -> mono if needed by averaging channels
    if channels == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32)
        audio = audio.reshape(-1, 2).mean(axis=1)
        frames = _float32_to_pcm16le_bytes(audio)
    return frames, sample_rate

def chunk_wav_to_pcm_chunks(wav: bytes, sz: int = 48_000) -> list[bytes]:
    """Strip WAV header and return PCM chunks to avoid header artifacts in streaming."""
    pcm, _sr = _wav_to_pcm(wav)
    return chunk_bytes(pcm, sz)

# ---------- pseudo-streaming class ----------
_SENTENCE_END_RE = re.compile(r'[.!?\u203c\u2047\u2048\u2049]+["\')\]]?\s*$')
_CLEAN_RE = re.compile(r"[^A-Za-z0-9 ,.!?';:\\-]+")

class KokoroStreamer:
    """
    Feed text deltas; on boundary/size/idle, synth in a background thread and
    call stream_callback({"audio": "<base64 wav bytes>"}).

    New:
      - Logs time-to-first-audio (TTFA) from first text delta.
      - Optional hooks: on_first_text, on_first_audio, on_ttfa_ms.
    """
    def __init__(
        self,
        stream_callback: Callable[[dict], None],
        *,
        voice: Optional[str] = None,
        lang_code: Optional[str] = None,
        min_chars: int = 120,
        max_wait_ms: int = 700,
        chunk_bytes_sz: int = 48_000,
        executor: Optional[concurrent.futures.Executor] = None,
        label: str = "kokoro",  # for logs
        on_first_text: Optional[Callable[[float], None]] = None,
        on_first_audio: Optional[Callable[[float], None]] = None,
        on_ttfa_ms: Optional[Callable[[float], None]] = None,
        transcription_start_ts: Optional[float] = None,  # absolute perf_counter when user stopped speaking
        on_tta_from_transcription_ms: Optional[Callable[[float], None]] = None,
    ):
        self.cb = stream_callback
        self.voice = voice or _STATE["voice"]
        self.lang = (lang_code or _STATE["lang_code"])[:1]
        self.min_chars = min_chars
        self.max_wait_ms = max_wait_ms
        self.chunk_bytes_sz = chunk_bytes_sz
        self.buf: List[str] = []
        self._last_add = time.perf_counter()
        self._executor = executor or _STREAM_EXECUTOR
        self._cancel = False
        self._lock = threading.Lock()

        # timing
        self._t_first_text: Optional[float] = None
        self._t_first_audio: Optional[float] = None
        self._t_transcription_start: Optional[float] = transcription_start_ts

        # hooks + label
        self._label = label
        self._on_first_text = on_first_text
        self._on_first_audio = on_first_audio
        self._on_ttfa_ms = on_ttfa_ms
        self._on_tta_from_transcription_ms = on_tta_from_transcription_ms

        kokoro_init(lang_code=self.lang, voice=self.voice)

    def feed_text(self, delta: str) -> None:
        if not delta:
            return
        clean = _CLEAN_RE.sub("", delta)
        if not clean:
            return
        with self._lock:
            if self._t_first_text is None:
                self._t_first_text = time.perf_counter()
                if self._on_first_text:
                    try:
                        self._on_first_text(self._t_first_text)
                    except Exception:
                        LOG.exception("on_first_text hook failed")
        self.buf.append(clean)
        self._last_add = time.perf_counter()
        txt = "".join(self.buf)
        if _SENTENCE_END_RE.search(txt) or len(txt) >= self.min_chars:
            self._flush_async(txt)
            self.buf.clear()

    def maybe_time_flush(self) -> None:
        if not self.buf:
            return
        if (time.perf_counter() - self._last_add) * 1000.0 >= self.max_wait_ms:
            self.flush()

    def flush(self) -> None:
        if self.buf:
            txt = "".join(self.buf); self.buf.clear()
            self._flush_async(txt)

    def cancel(self) -> None:
        self.buf.clear()
        self._cancel = True

    def ttfa_ms(self) -> Optional[float]:
        """Return time-to-first-audio in ms if both events happened."""
        with self._lock:
            if self._t_first_text is not None and self._t_first_audio is not None:
                return (self._t_first_audio - self._t_first_text) * 1000.0
        return None

    def set_transcription_start(self, ts: float) -> None:
        """Set the perf_counter timestamp for when transcription began (e.g., user stopped speaking)."""
        with self._lock:
            self._t_transcription_start = ts

    # internal
    def _flush_async(self, text: str) -> None:
        clean_text = _CLEAN_RE.sub("", text)
        if not clean_text.strip():
            return
        if self._cancel:
            return
        def run():
            try:
                wav = kokoro_tts_wav_bytes(clean_text, voice=self.voice, lang_code=self.lang)
                if not wav or self._cancel:
                    return

                first_chunk = True
                for part in chunk_wav_to_pcm_chunks(wav, sz=self.chunk_bytes_sz):
                    if self._cancel:
                        break

                    # mark first audio time
                    if first_chunk:
                        first_chunk = False
                        with self._lock:
                            if self._t_first_audio is None:
                                self._t_first_audio = time.perf_counter()
                                # compute & log TTFA if we saw text
                                if self._t_first_text is not None:
                                    ttfa_ms = (self._t_first_audio - self._t_first_text) * 1000.0
                                    LOG.info("%s.ttfa_ms=%.1f", self._label, ttfa_ms)
                                    if self._on_first_audio:
                                        try: self._on_first_audio(self._t_first_audio)
                                        except Exception: LOG.exception("on_first_audio hook failed")
                                    if self._on_ttfa_ms:
                                        try: self._on_ttfa_ms(ttfa_ms)
                                        except Exception: LOG.exception("on_ttfa_ms hook failed")
                                    if self._t_transcription_start is not None:
                                        tta_from_trans_ms = (self._t_first_audio - self._t_transcription_start) * 1000.0
                                        LOG.info("%s.ttfa_from_transcription_ms=%.1f", self._label, tta_from_trans_ms)
                                        if self._on_tta_from_transcription_ms:
                                            try: self._on_tta_from_transcription_ms(tta_from_trans_ms)
                                            except Exception: LOG.exception("on_tta_from_transcription_ms hook failed")

                    self.cb({"audio": base64.b64encode(part).decode("ascii")})
            except Exception:
                LOG.exception("kokoro synth/emit failed")
        try:
            if self._executor:
                self._executor.submit(run)
            else:
                concurrent.futures.ThreadPoolExecutor(max_workers=1).submit(run)
        except Exception:
            LOG.exception("kokoro executor submit failed")
