

SPEAKER = 0
MAX_AUDIO_LENGTH_MS = 110_000
TEMPERATURE = 0.8
TOPK = 50
DEVICE = "cuda"

# Context segments (load if files exist; otherwise empty)
transcripts = [
    '''Excuse me, I need some help. I'm looking to upgrade my smartphone, and my main priority is finding something with an absolutely top-tier camera for photography''',
    '''Of course! For top-tier photography around that price point, I have two fantastic recommendations. First, there's the Pixel 9 Pro XL. It's famous for its AI-powered photo processing which is incredible for portraits and low-light shots. It costs $1099, we have 45 in stock, it's rated 4.8 stars, and you'll find it in Aisle 3, Shelf 1. The second option is the iPhone 15 Pro. It offers a more professional-grade video recording experience and its camera system is extremely consistent and reliable. It's priced at $1199, with 60 in stock, a 4.9-star rating, and it's right next to the Pixel in Aisle 3, Shelf 2''',
    '''That's very helpful, thank you. Between the two, which one has a better zoom capability?''',
    '''That's a great question. Both have excellent zoom, but they excel in different ways.''',

    '''The Pixel 9 Pro XL often uses its AI to produce incredibly sharp, digitally enhanced zoom photos. The iPhone 15 Pro, on the other hand, is known for its high-quality optical zoom'''
]
speakers = [1, 0, 1, 0, 0]
audio_paths = [r'tts_stt\audios\User1.wav',
                r'tts_stt\audios\Bot1.wav',
                
                r'tts_stt\audios\User2.wav',
                r'tts_stt\audios\Bot2.wav',
                r'tts_stt\audios\Bot3.wav',
]

#checking if audio files exist
import os
for path in audio_paths:
    if not os.path.exists(path):
        print(f"Warning: Audio file {path} does not exist.")