from pathlib import Path
import torch

SPEAKER = 0
MAX_AUDIO_LENGTH_MS = 110_000
TEMPERATURE = 0.8
TOPK = 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ASSETS_DIR = Path(__file__).parent / "audios"

transcripts = [
    "Excuse me, I need some help. I'm looking to upgrade my smartphone, and my main priority is finding something with an absolutely top-tier camera for photography",
    "Of course! For top-tier photography around that price point, I have two fantastic recommendations. First, there's the Pixel 9 Pro XL...",
    "That's very helpful, thank you. Between the two, which one has a better zoom capability?",
    "That's a great question. Both have excellent zoom, but they excel in different ways.",
    "The Pixel 9 Pro XL often uses its AI to produce incredibly sharp, digitally enhanced zoom photos...",
]
speakers = [1, 0, 1, 0, 0]

audio_paths = [
    str(ASSETS_DIR / "User1.wav"),
    str(ASSETS_DIR / "Bot1.wav"),
    str(ASSETS_DIR / "User2.wav"),
    str(ASSETS_DIR / "Bot2.wav"),
    str(ASSETS_DIR / "Bot3.wav"),
]

for path in audio_paths:
    if not Path(path).exists():
        print(f"Warning: Audio file {path} does not exist.")
