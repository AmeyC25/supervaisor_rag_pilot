# import torch
# import torchaudio
# from pathlib import Path
# from csm_streaming.generator import Segment
# from .config import transcripts, speakers, audio_paths

# def _safe_load_audio(path: str) -> torch.Tensor | None:
#     p = Path(path)
#     if not p.exists():
#         return None
#     try:
#         wav, sr = torchaudio.load(str(p))
#         if wav.ndim == 2 and wav.shape[0] > 1:
#             wav = wav.mean(dim=0, keepdim=True)  # mono
#         elif wav.ndim == 1:
#             wav = wav.unsqueeze(0)
#         wav_24k = torchaudio.functional.resample(wav.squeeze(0), orig_freq=sr, new_freq=24_000)
#         return wav_24k
#     except Exception as e:
#         print(f"[CONTEXT] Failed to load {path}: {e}")
#         return None

# CONTEXT_SEGMENTS: list[Segment] = []
# for t, s, p in zip(transcripts, speakers, audio_paths):
#     a = _safe_load_audio(p)
#     if a is not None:
#         CONTEXT_SEGMENTS.append(Segment(text=t, speaker=s, audio=a))



import torch
import torchaudio
import torch.nn.functional as F
from pathlib import Path
from csm_streaming.generator import Segment
from .config import transcripts, speakers, audio_paths

_TARGET_SR = 24_000
_FRAME = 1920  # Mimi / audio tokenizer frame size

def _load_mono_24k_mimi_safe(path: str, max_seconds: float | None = None) -> torch.Tensor | None:
    """
    Returns a 1-D float32 tensor at 24 kHz whose length is a multiple of 1920.
    Pads with zeros to the next multiple (or crops to a multiple if max_seconds used).
    """
    p = Path(path)
    if not p.exists():
        return None

    try:
        wav, sr = torchaudio.load(str(p))  # (channels, samples), usually float32 in [-1,1]
        # to mono
        if wav.ndim != 2:
            return None
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        elif wav.shape[0] == 1:
            pass
        else:
            return None

        # resample to 24k
        if sr != _TARGET_SR:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=_TARGET_SR)

        x = wav.squeeze(0).to(torch.float32).contiguous()

        if x.numel() == 0:
            return None

        # safety: clamp to [-1, 1] in case backend produced >1.0 abs
        mx = x.abs().max()
        if torch.isfinite(mx) and mx > 1.0:
            x = x / mx
        x = torch.clamp(x, -1.0, 1.0)

        # optional cap (helps keep context short). We crop to a multiple.
        if max_seconds is not None and max_seconds > 0:
            max_len = int(_TARGET_SR * max_seconds)
            if x.numel() > max_len:
                # crop down to nearest multiple of _FRAME
                max_len = max_len - (max_len % _FRAME)
                x = x[:max_len].contiguous()

        # pad tail to next multiple of 1920
        r = int(x.numel() % _FRAME)
        if r != 0:
            x = F.pad(x, (0, _FRAME - r))

        # final sanity
        assert x.ndim == 1 and (x.numel() % _FRAME == 0)
        return x

    except Exception as e:
        print(f"[CONTEXT] Failed to load {path}: {e}")
        return None


CONTEXT_SEGMENTS: list[Segment] = []
for t, s, p in zip(transcripts, speakers, audio_paths):
    a = _load_mono_24k_mimi_safe(p, max_seconds=None)  # or e.g. max_seconds=6.0
    if a is not None:
        CONTEXT_SEGMENTS.append(Segment(text=t, speaker=s, audio=a))

# Optional runtime check:
# for i, seg in enumerate(CONTEXT_SEGMENTS):
#     L = len(seg.audio)
#     if L % _FRAME != 0:
#         print(f"[WARN] context {i} length {L} is not multiple of 1920")
