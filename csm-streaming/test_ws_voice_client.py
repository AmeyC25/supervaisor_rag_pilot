#!/usr/bin/env python3
import argparse
import asyncio
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import websockets
except ImportError as e:
    print("This script requires the 'websockets' package. Install via:\n  pip install websockets soundfile numpy", file=sys.stderr)
    raise

"""
Test client for FastAPI WebSocket endpoint: ws://<host>:<port>/ws/voice

Server message types (JSON):
- {"type": "user_transcript", "data": <text>}
- {"type": "text_chunk", "data": <partial text>}
- {"type": "audio_chunk", "data": <base64-encoded WAV bytes>}
- {"type": "turn_end"}

Flow:
1) Connect to ws://host/ws/voice
2) Send one binary message containing your audio file bytes (WAV/OGG/etc)
3) Receive streaming messages; print text as it arrives
4) Reassemble TTS audio chunks into a single WAV file
"""

def read_audio_file_bytes(path: Path) -> bytes:
    """Return raw bytes from any audio file path."""
    return path.read_bytes()

def wav_bytes_to_float32_pcm(wav_bytes: bytes):
    """
    Decode WAV bytes -> (float32 np.array [n_samples], sample_rate).
    The server sends WAV in each chunk; we decode and concatenate PCM later.
    """
    with io.BytesIO(wav_bytes) as bio:
        audio, sr = sf.read(bio, dtype="float32", always_2d=False)
    # Ensure mono/1D float32
    if isinstance(audio, np.ndarray) and audio.ndim == 2:
        # If stereo, average to mono
        audio = audio.mean(axis=1).astype("float32")
    return audio.astype("float32"), sr

def write_combined_wav(chunks_pcm, samplerate: int, out_path: Path):
    """
    Concatenate PCM chunks (float32) and write a single WAV.
    """
    if not chunks_pcm:
        print("[i] No audio chunks received; skipping WAV write.")
        return
    pcm = np.concatenate(chunks_pcm, axis=0).astype("float32")
    sf.write(out_path.as_posix(), pcm, samplerate, format="WAV", subtype="FLOAT")
    print(f"[✓] Wrote combined TTS audio to: {out_path}")

async def run_test(url: str, audio_path: Path, out_wav: Path, verbose: bool):
    # Load input audio bytes (e.g., a short 5–10s WAV/OGG recorded at ~16kHz+)
    payload = read_audio_file_bytes(audio_path)
    print(f"[→] Connecting to {url}")
    async with websockets.connect(url, max_size=64 * 1024 * 1024) as ws:
        print(f"[✓] Connected. Sending audio: {audio_path.name} ({len(payload)} bytes)")
        await ws.send(payload)  # one binary message

        text_full = []
        pcm_chunks = []
        tts_sr = None

        while True:
            # Server sends text+audio as JSON messages (not binary) except our initial audio upload
            raw = await ws.recv()
            # The server sends everything after our upload as text JSON frames.
            # (If your server ever sends binary frames for audio, handle that here.)
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                # Unexpected non-JSON frame
                print("[!] Received non-JSON frame; ignoring.")
                continue

            mtype = msg.get("type")
            data = msg.get("data")

            if mtype == "user_transcript":
                print(f"\n[User/STT] {data}")

            elif mtype == "text_chunk":
                # Streamed assistant text
                text_full.append(data)
                if verbose:
                    print(data, end="", flush=True)

            elif mtype == "audio_chunk":
                # Base64-encoded WAV bytes; decode and append as PCM
                wav_bytes = base64.b64decode(data)
                pcm, sr = wav_bytes_to_float32_pcm(wav_bytes)
                if tts_sr is None:
                    tts_sr = sr
                elif tts_sr != sr:
                    # Extremely unlikely given server code; resample if ever needed.
                    print(f"[!] Mixed sample rates detected: first={tts_sr}, now={sr}. Keeping first.")
                pcm_chunks.append(pcm)

            elif mtype == "turn_end":
                print("\n[✓] turn_end received.")
                break

            else:
                print(f"[?] Unknown message type: {mtype}")

        # Persist combined audio if any
        if tts_sr is None:
            print("[i] No TTS audio received from server.")
        else:
            write_combined_wav(pcm_chunks, tts_sr, out_wav)

        assistant_text = "".join(text_full).strip()
        if assistant_text:
            print("\n[Assistant]\n" + assistant_text)
        else:
            print("\n[Assistant] (no text received)")

def parse_args():
    p = argparse.ArgumentParser(description="Test client for /ws/voice")
    p.add_argument("--url", default="ws://127.0.0.1:8000/ws/voice",
                   help="WebSocket URL of the server (default: ws://127.0.0.1:8000/ws/voice)")
    p.add_argument("--audio", required=True,
                   help="Path to an audio file to send (wav/ogg/mp3).")
    p.add_argument("--out", default="output.wav", help="Where to save combined TTS audio (default: output.wav)")
    p.add_argument("-v", "--verbose", action="store_true", help="Print streamed text chunks as they arrive")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    url = args.url
    apath = Path(args.audio).expanduser().resolve()
    if not apath.exists():
        print(f"Audio file not found: {apath}", file=sys.stderr)
        sys.exit(1)
    out = Path(args.out).expanduser().resolve()

    try:
        asyncio.run(run_test(url, apath, out, args.verbose))
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user")
