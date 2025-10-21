import argparse
import asyncio
import base64
import io
import json
import sys
import threading
import queue
import os  # Added for environment variables
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
import numpy as np
import sounddevice as sd
import soundfile as sf
import websockets

# ---------- Helpers ----------

def http_to_ws(url: str) -> str:
    p = urlparse(url)
    scheme = "wss" if p.scheme == "https" else "ws"
    return f"{scheme}://{p.netloc}"

def pack_frame(audio_bytes: bytes, meta: dict) -> bytes:
    meta_json = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    header = len(meta_json).to_bytes(4, "little", signed=False)
    return header + meta_json + audio_bytes

@dataclass
class Settings:
    base_url: str
    ws_url: str
    # --- MODIFIED: Added session_id ---
    session_id: str
    sample_rate: int = 16000
    block_ms: int = 30
    device: str | None = None

# ---------- Playback (assistant audio) ----------

class Playback:
    def __init__(self):
        self._q: "queue.Queue[bytes | str]" = queue.Queue(maxsize=60)
        self._dev = sd.OutputStream(
            samplerate=24000,
            channels=1,
            dtype="float32",
            blocksize=1024 * 4,
        )
        self._lock = threading.Lock()
        self._running = False

    def _play_loop(self):
        self._dev.start()
        while self._running:
            try:
                item = self._q.get(timeout=0.1)
                if not self._running:
                    break
                if isinstance(item, str) and item == "__STOP__":
                    break
                
                # --- MODIFIED: Handle potential invalid audio data ---
                if not isinstance(item, bytes) or len(item) < 44:
                    print(f"\n[playback] skipping invalid audio chunk, len={len(item)}\n", file=sys.stderr)
                    continue
                    
                bio = io.BytesIO(item)
                try:
                    data, sr = sf.read(bio, dtype="float32")
                    if sr != self._dev.samplerate:
                        print(f"\n[playback] Warning: audio samplerate mismatch, expected {self._dev.samplerate} got {sr}\n", file=sys.stderr)
                    self._dev.write(data)
                except Exception as e:
                    print(f"\n[playback] error reading audio chunk: {e}\n", file=sys.stderr)
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"\n[playback] loop error: {e}\n", file=sys.stderr)
                break
        self._dev.stop(ignore_errors=True)

    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            threading.Thread(target=self._play_loop, daemon=True).start()

    def stop(self):
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._q.put_nowait("__STOP__")

    def push(self, audio_bytes: bytes):
        if not self._running:
            return
        try:
            self._q.put_nowait(audio_bytes)
        except queue.Full:
            print("\n[playback] queue full, dropping audio\n", file=sys.stderr)

# ---------- Mic (user audio) ----------

class Mic:
    def __init__(self, settings: Settings):
        self._q: "queue.Queue[bytes]" = queue.Queue(maxsize=10)
        self._lock = threading.Lock()
        self._running = False
        self._settings = settings

    def _read_loop(self):
        block_size = (self._settings.block_ms * self._settings.sample_rate) // 1000
        try:
            with sd.InputStream(
                samplerate=self._settings.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=block_size,
                device=self._settings.device,
            ) as stream:
                print("\n[mic] recording started (press Ctrl+C to stop)...")
                while self._running:
                    try:
                        frame, _ = stream.read(block_size)
                        self._q.put(frame.tobytes())
                    except sd.PortAudioError as e:
                        print(f"\n[mic] read error: {e}\n", file=sys.stderr)
                        break
        except Exception as e:
            print(f"\n[mic] stream error: {e}\n", file=sys.stderr)
        finally:
            print("\n[mic] recording stopped")

    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            threading.Thread(target=self._read_loop, daemon=True).start()

    def stop(self):
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._q.put_nowait(b"")

    def pop(self) -> bytes | None:
        if not self._running:
            return None
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

# ---------- Main Client ----------

async def run_client(settings: Settings):
    mic = Mic(settings)
    playback = Playback()
    stop_event = asyncio.Event()

    # --- MODIFIED: Add X-Session-Id header ---
    headers = {"X-Session-Id": settings.session_id}
    url = f"{settings.ws_url}/ws/voice"
    
    print(f"[client] connecting to {url} with session {settings.session_id}...")
    
    async with websockets.connect(url, extra_headers=headers) as ws:
        print("[client] connected!")
        playback.start()
        mic.start()

        async def recv_task():
            """Receives messages from server and handles them."""
            print("[recv] task started")
            while not stop_event.is_set():
                try:
                    msg = await ws.recv()
                    data = json.loads(msg)
                    etype = data.get("type")

                    # --- MODIFIED: This is the critical change ---
                    if etype == "canvas_update":
                        print("\n" + "="*30 + " CANVAS UPDATE " + "="*30)
                        print(json.dumps(data.get("data"), indent=2))
                        print("="*75 + "\n")
                    
                    elif etype == "user_transcript":
                        print(f"\n[USER]: {data.get('data')}\n")
                    
                    elif etype == "assistant_transcript":
                        print(f"\n[ASSISTANT]: {data.get('data')}\n")

                    elif etype == "text_chunk":
                        print(data.get("data", ""), end="", flush=True)

                    elif etype == "audio_chunk":
                        # print(".", end="", flush=True) # Too noisy
                        audio_bytes = base64.b64decode(data.get("data", ""))
                        if len(audio_bytes) > 44:
                            playback.push(audio_bytes)
                    
                    elif etype == "error":
                        print(f"\n!!! SERVER ERROR: {data.get('data')} !!!\n")
                    
                    else:
                        # Print any other message for debugging
                        print(f"\n[SERVER_MSG]: {json.dumps(data, indent=2)}\n")

                except (websockets.ConnectionClosed, websockets.ConnectionClosedOK):
                    print("\n[recv] connection closed")
                    break
                except Exception as e:
                    print(f"\n[recv] error: {e}")
                    break
            stop_event.set()

        async def send_task():
            """Sends microphone audio to server."""
            print("[send] task started")
            seq = 0
            try:
                while not stop_event.is_set():
                    pcm = mic.pop()
                    if not pcm:
                        await asyncio.sleep(0.01)  # tiny pause
                        continue
                    if stop_event.is_set():
                        break
                    meta = {"sampleRate": settings.sample_rate, "seq": seq}
                    frame = pack_frame(pcm, meta)
                    await ws.send(frame)
                    seq += 1
            except Exception as e:
                print(f"\n[send] error: {e}\n", file=sys.stderr)
            finally:
                mic.stop()

        await asyncio.gather(recv_task(), send_task())

    playback.stop()
    print("\n[client] disconnected")

def main():
    parser = argparse.ArgumentParser()
    # --- MODIFIED: Changed default URL ---
    parser.add_argument("--url", default=None, help="Server base URL (default: http://localhost:8000)")
    
    # --- MODIFIED: Added session-id ---
    parser.add_argument("--session-id", default=None, help="Session ID to use")
    
    parser.add_argument("--rate", type=int, default=16000, help="Mic sample rate (default 16000)")
    parser.add_argument("--block-ms", type=int, default=30, help="Mic frame size in ms")
    parser.add_argument("--device", default=None, help="sounddevice input device name or index")
    args = parser.parse_args()

    # --- MODIFIED: Updated URL and Session logic ---
    base_url = args.url or os.environ.get("VOICE_BASE_URL") or "http://localhost:8000"
    session_id = args.session_id or os.environ.get("X_SESSION_ID")
    
    if not session_id:
        print("Error: --session-id is required.")
        print("1. Run `curl -X POST http://localhost:8000/sessions` to get a session ID.")
        print("2. Run this script again with `... --session-id YOUR_ID_HERE`")
        sys.exit(1)
        
    ws_url = http_to_ws(base_url)
    settings = Settings(
        base_url=base_url,
        ws_url=ws_url,
        session_id=session_id,
        sample_rate=args.rate,
        block_ms=args.block_ms,
        device=args.device,
    )
    
    try:
        asyncio.run(run_client(settings))
    except KeyboardInterrupt:
        print("\n[main] user interrupted")
    except Exception as e:
        print(f"\n[main] error: {e}")

if __name__ == "__main__":
    main()