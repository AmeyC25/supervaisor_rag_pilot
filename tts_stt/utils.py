
import torch
import torchaudio
import os, sys, types, importlib.machinery

from csm_streaming.generator import load_csm_1b, Generator, Segment
from .config import transcripts, speakers, audio_paths

def _safe_load_audio(path: str) -> torch.Tensor | None:
    if not os.path.exists(path):
        return None
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0, keepdim=True) if wav.ndim == 2 else wav  # mono
    return torchaudio.functional.resample(wav.squeeze(0), orig_freq=sr, new_freq=24_000)


CONTEXT_SEGMENTS: list[Segment] = []
for t, s, p in zip(transcripts, speakers, audio_paths):
    a = _safe_load_audio(p)
    p
    if a is not None:
        CONTEXT_SEGMENTS.append(Segment(text=t, speaker=s, audio=a))

