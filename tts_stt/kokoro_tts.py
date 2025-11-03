
import sys, json, asyncio, logging, threading, functools, traceback, re, base64
from typing import Optional, List
import numpy as np
import torch
import wave
import io

try:
    from kokoro import KPipeline as _KokoroPipeline
except Exception as e:
    _KokoroPipeline = None
    logging.getLogger(__name__).exception("kokoro import failed; TTS fallback disabled")

_TorchTensor = torch.Tensor

_KOKORO = {"pipe": None, "lock": threading.Lock(), "lang_code": "a", "voice": "af_kore"}

def get_kokoro_pipeline(lang_code: str = "a"):
    log = logging.getLogger("kokoro")
    if _KokoroPipeline is None:
        log.error("Kokoro not available (import failed).")
        return None
    if _KOKORO["pipe"] is None:
        with _KOKORO["lock"]:
            if _KOKORO["pipe"] is None:
                try:
                    _KOKORO["pipe"] = _KokoroPipeline(lang_code=lang_code)
                    _KOKORO["lang_code"] = lang_code
                    log.info("Kokoro pipeline initialised lang_code=%s", lang_code)
                except Exception:
                    log.exception("Kokoro pipeline init failed")
                    return None
    return _KOKORO["pipe"]

def _to_f32_np(audio):
    """
    Accept torch.Tensor or np.ndarray and return float32 numpy 1-D array.
    """
    if isinstance(audio, _TorchTensor):
        # ensure 1-D CPU float32
        a = audio.detach().cpu()
        if a.dtype != torch.float32:
            a = a.float()
        a_np = a.numpy()
    elif isinstance(audio, np.ndarray):
        a_np = audio
        if a_np.dtype != np.float32:
            a_np = a_np.astype(np.float32)
    else:
        return None

    # flatten (kokoro should be mono, but guard anyway)
    if a_np.ndim > 1:
        a_np = a_np.reshape(-1)
    return a_np

def float32_to_pcm16le_bytes(audio_f32: np.ndarray) -> bytes:
    a = np.clip(audio_f32, -1.0, 1.0).astype(np.float32, copy=False)
    pcm = (a * 32767.0).astype("<i2", copy=False)  # int16 little-endian
    return pcm.tobytes()

def wav_wrap(pcm16: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()

def chunk_bytes(b: bytes, sz: int = 48_000) -> list[bytes]:
    return [b[i:i+sz] for i in range(0, len(b), sz)]

def kokoro_tts_wav_bytes(text: str, voice: str | None = None, lang_code: str | None = None) -> bytes:
    """
    Generate 24kHz WAV bytes with Kokoro.
    Handles torch.Tensor or np.ndarray segments.
    Returns b"" if unavailable/failed.
    """
    log = logging.getLogger("kokoro")
    if not text or not text.strip():
        log.warning("kokoro_tts called with empty text")
        return b""

    voice = voice or _KOKORO.get("voice", "af_kore")
    lang_code = (lang_code or _KOKORO.get("lang_code") or "a")[:1]

    pipe = get_kokoro_pipeline(lang_code=lang_code)
    if pipe is None:
        log.error("kokoro_tts aborted: pipeline unavailable")
        return b""

    try:
        segs = []
        count = 0
        for i, (gs, ps, audio) in enumerate(pipe(text, voice=voice, speed=1, split_pattern=r"\n+")):
            count += 1
            a_np = _to_f32_np(audio)
            if a_np is None:
                log.error("kokoro: segment %d has unsupported type: %s", i, type(audio))
                continue
            segs.append(a_np)
            log.debug("kokoro: seg=%d len=%d dtype=float32", i, len(a_np))

        if count == 0 or not segs:
            log.error("kokoro: no segments produced (voice=%s, lang=%s)", voice, lang_code)
            return b""

        audio_f32 = np.concatenate(segs, axis=0)
        pcm = float32_to_pcm16le_bytes(audio_f32)
        wav = wav_wrap(pcm, sample_rate=24000, channels=1)
        log.info("kokoro: generated audio len=%.2fs bytes=%d", len(audio_f32)/24000.0, len(wav))
        return wav

    except Exception:
        log.error("kokoro generation failed:\n%s", traceback.format_exc())
        return b""
