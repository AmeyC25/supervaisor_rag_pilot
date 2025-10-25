from pathlib import Path
import torch

import re


SPEAKER = 0
MAX_AUDIO_LENGTH_MS = 110_000
TEMPERATURE = 1.28
TOPK = 90

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ASSETS_DIR = Path(__file__).parent / "audios"

transcripts = [


    "That's a great question, Both have excellent zoom but they excel in different ways ",
    "The Pixel 9 Pro XL often uses its AI to produce incredibly sharp digitally enhanced zoom photos, the iphone 15 pro on the other hand is known for its high quality optical zoom  ",
    "Could you clarify what products are you interested in ",
    "Would you like to know about its ingredients or price ",

]
speakers = [0, 0, 0, 0]

audio_paths = [

    str(ASSETS_DIR / "Bot2.wav"),
    str(ASSETS_DIR / "Bot3.wav"),
    str(ASSETS_DIR / "bot4.wav"),
    str(ASSETS_DIR / "BOT5.wav")
]

for path in audio_paths:
    if not Path(path).exists():
        print(f"Warning: Audio file {path} does not exist.")
