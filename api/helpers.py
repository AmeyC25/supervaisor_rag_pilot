import io
import wave
import logging
from tts_stt.kokoro_tts import kokoro_tts_wav_bytes


def pcm16le_to_wav_bytes(pcm: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw PCM16LE into a minimal WAV container (mono)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)          # 16-bit samples
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()

###KOKORO TTS
def kokoro_readiness_check():
    log = logging.getLogger("kokoro")
    try:
        wav = kokoro_tts_wav_bytes("Kokoro ready.", voice="af_kore", lang_code="a")
        if not wav:
            log.error("Kokoro readiness: FAILED (no audio). Check logs above.")
        else:
            log.info("Kokoro readiness: OK (bytes=%d)", len(wav))
    except Exception:
        log.exception("Kokoro readiness: exception")

