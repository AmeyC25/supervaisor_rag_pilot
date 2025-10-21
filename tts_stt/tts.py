import io
import logging
import traceback

import torch
import soundfile as sf

from csm_streaming.generator import load_csm_1b, Generator, Segment
from .config import DEVICE, SPEAKER, MAX_AUDIO_LENGTH_MS, TEMPERATURE, TOPK

logger = logging.getLogger("voice-server")

# Device fallback at load time
_device = DEVICE
if _device == "cuda" and not torch.cuda.is_available():
    logger.warning("CUDA not available; falling back to CPU for TTS")
    _device = "cpu"

tts_generator: Generator = load_csm_1b(_device)

MIN_WAV_BYTES = 44  # WAV header

async def tts_stream(text: str, segments: list[Segment] | None = None):
    """
    Async generator: yields WAV bytes for the given text.
    """
    if not text:
        return

    try:
        if _device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        yielded = 0
        for chunk in tts_generator.generate_stream(
            text=text,
            speaker=SPEAKER,
            context=segments or [],
            max_audio_length_ms=MAX_AUDIO_LENGTH_MS,
            temperature=TEMPERATURE,
            topk=TOPK,
        ):
            if not isinstance(chunk, torch.Tensor):
                continue
            if torch.isnan(chunk).any() or chunk.numel() < 100:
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
                    logger.debug(f"[TTS] yield #{yielded}, bytes={len(data)}")
                    yield data
                else:
                    logger.warning(f"[TTS] too-small WAV chunk: {len(data)} bytes")
            finally:
                buf.close()

        if yielded == 0:
            logger.error("[TTS] No audio chunks produced for input.")

    except Exception:
        logger.error("CSM TTS error:\n" + traceback.format_exc())
        return  # do not yield empty bytes
