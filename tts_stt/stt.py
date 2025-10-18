import os
from faster_whisper import WhisperModel  # FastWhisper
from .config import DEVICE
import soundfile as sf
import numpy as np
import io
import torch
import torchaudio
device_w = 'cpu'
# ---------- FastWhisper (faster-whisper) ----------
FASTWHISPER_MODEL = os.getenv("FASTWHISPER_MODEL", "base.en")
_whisper_compute = "float16" if device_w == "cuda" else "int8"
whisper_model = WhisperModel(FASTWHISPER_MODEL, device=device_w, compute_type=_whisper_compute)



async def stt_function(audio_bytes: bytes) -> str:
    """
    Transcribe with faster-whisper.
    - Input: raw WAV/OGG/etc bytes from WebSocket.
    - Output: plain text transcript (trimmed).
    """
    try:
        with io.BytesIO(audio_bytes) as bio:
            samples, sr = sf.read(bio, dtype="float32")

        # Convert to mono float32 16kHz
        if isinstance(samples, np.ndarray) and samples.ndim == 2:
            samples = samples[:, 0]
        if sr != 16_000:
            wav = torch.from_numpy(samples).unsqueeze(0)  # [1, n]
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=16_000)
            samples = wav.squeeze(0).cpu().numpy().astype("float32")

        # Transcribe
        segments, _info = whisper_model.transcribe(
            samples,
            language="en",
            beam_size=1,
            vad_filter=True
        )
        text_parts = []
        for seg in segments:
            # seg.text already has leading space; normalize
            text_parts.append(seg.text.strip())
        return " ".join(p for p in text_parts if p).strip() or " "
    except Exception:
        print("STT error")
        import traceback
        traceback.print_exc()
        # logger.exception("STT error")
        return " "

