import asyncio
import logging
import math
from typing import Any

import numpy as np
from fastapi import WebSocket
from scipy.signal import resample_poly
from starlette.websockets import WebSocketState


async def send_json_safe(ws: WebSocket, payload: dict, lock: asyncio.Lock, logger: logging.Logger) -> bool:
    if ws.client_state != WebSocketState.CONNECTED:
        return False
    try:
        async with lock:
            await ws.send_json(payload)
        return True
    except Exception as e:
        logger.warning("send_json_failed", exc_info=e)
        return False


async def q_put_or_drop(q: asyncio.Queue, item: Any, name: str, logger: logging.Logger) -> None:
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        logger.warning("queue_full_drop", extra={"queue": name})


def decode_and_resample(audio_data: bytes, original_sample_rate: int, target_sample_rate: int = 16000) -> bytes:
    if not audio_data:
        return b""
    if original_sample_rate == target_sample_rate:
        return audio_data
    try:
        audio_np = np.frombuffer(audio_data, dtype=np.int16)
        gcd = math.gcd(original_sample_rate, target_sample_rate) or 1
        up = target_sample_rate // gcd
        down = original_sample_rate // gcd
        resampled_audio = resample_poly(audio_np, up, down)
        resampled_audio = np.clip(np.round(resampled_audio), -32768, 32767).astype(np.int16)
        return resampled_audio.tobytes()
    except Exception as e:
        logger = logging.getLogger("voice-server")
        logger.error(f"Resampling error: {e}")
        return b""
