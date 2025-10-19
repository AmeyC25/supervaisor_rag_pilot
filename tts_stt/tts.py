import os, sys, types, importlib.machinery

from csm_streaming.generator import load_csm_1b, Generator, Segment
from .config import DEVICE, SPEAKER, MAX_AUDIO_LENGTH_MS, TEMPERATURE, TOPK
import torch
import io
import soundfile as sf
import traceback

# ---------- TTS (CSM-1B) ----------
tts_generator: Generator = load_csm_1b(DEVICE)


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
            #saving audio for debugging end
            
            yield buf.getvalue()

    except Exception:
        print("CSM TTS error")
        print(traceback.format_exc())
        # logger.exception("CSM TTS error")
        yield b''

