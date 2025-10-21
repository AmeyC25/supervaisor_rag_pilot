import torch
import torchaudio
from pathlib import Path
from csm_streaming.generator import Segment
from .config import transcripts, speakers, audio_paths

def _safe_load_audio(path: str) -> torch.Tensor | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        wav, sr = torchaudio.load(str(p))
        if wav.ndim == 2 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)  # mono
        elif wav.ndim == 1:
            wav = wav.unsqueeze(0)
        wav_24k = torchaudio.functional.resample(wav.squeeze(0), orig_freq=sr, new_freq=24_000)
        return wav_24k
    except Exception as e:
        print(f"[CONTEXT] Failed to load {path}: {e}")
        return None

CONTEXT_SEGMENTS: list[Segment] = []
for t, s, p in zip(transcripts, speakers, audio_paths):
    a = _safe_load_audio(p)
    if a is not None:
        CONTEXT_SEGMENTS.append(Segment(text=t, speaker=s, audio=a))
