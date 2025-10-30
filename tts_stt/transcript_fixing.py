import json
from pathlib import Path
path = Path("product.json")
# with open("product.json", "r") as f:
text = path.read_text(encoding="utf-8").strip()
# data = 
ENTITY_LIST = [i["title"] for i in json.loads(text)["products"]]

import base64, mimetypes, os
from pathlib import Path
from typing import Iterable
import time
from openai import OpenAI
import requests

# Point the OpenAI SDK to your local OpenAI-compatible server (e.g., vLLM) on :8000
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "qwen2.5-3b-instruct")  # must match your served model name

VLLM_AUDIO_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8002/v1")
VLLM_AUDIO_MODEL = os.getenv("VLLM_MODEL", "qwen2-audio-7b-instruct")  # must match your served model name

# fallback to local Ollama server
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")  # e.g., qwen2.5:7b-instruct


client = OpenAI(base_url=VLLM_BASE_URL, api_key='EMPTY')
audio_client = OpenAI(base_url=VLLM_AUDIO_BASE_URL, api_key='EMPTY')

def _build_prompt(transcript: str, entities: list[str] | None) -> str:
    entities = entities or []
    entity_bullets = "\n".join(f"- {e}" for e in entities) if entities else "(none)"
    return f"""
You are a careful transcription corrector.

Goal:
- Fix mishearings from audio (homophones, mispronunciations), spacing, casing, and obvious grammar.
- Do NOT invent content or change meaning.
- Keep timestamps and speaker labels if present (e.g., "00:03:21", "Speaker 1:").
- Convert spoken punctuation words (like "comma", "period") to punctuation only when clearly intended.
- Keep acronyms uppercase (e.g., API, SQL).
- Numbers: keep as spoken unless clearly a standard numeric expression (dates, currency, measurements, SKUs).
- Keep style/tone; prefer minimal edits that improve clarity.
- If the language isn't English, correct in that language.

Entity normalization:
- If the text clearly refers to any of these entities, correct to EXACT spelling/case below.
- If uncertain, leave as-is (do not aggressively over-correct).

Entities:
{entity_bullets}

Transcript:
<<<
{transcript}
>>>

Return ONLY the corrected transcript, nothing else.
""".strip()


def fix_transcript(transcript: str, entities: list[str] = ENTITY_LIST) -> str:
    """
    Local OpenAI SDK version:
      - Uses OpenAI Python SDK against a local OpenAI-compatible server (e.g., vLLM) on port 8000.
      - Expects /v1/chat/completions to be available.
    """
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("transcript must be a non-empty string")
    if entities is not None and not isinstance(entities, (list, tuple)):
        raise ValueError("entities must be a list/tuple of strings or None")
    prompt = _build_prompt(transcript, entities)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful transcription corrector. Follow the user's rules exactly."
            ),
        },
        {"role": "user", "content": prompt},
        ]

    try:
        resp = client.chat.completions.create(
            model=VLLM_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=1024
        )
    except Exception as e:
        print(f"Local OpenAI-compatible request failed: {e}")
        print("Falling back to Ollama...")
        #Fallback to Ollama
        url = f"{OLLAMA_HOST}/api/generate"
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            # low temperature for deterministic edits
            "options": {
                "temperature": 0.1,
                # Uncomment to cap tokens/speed up:
                # "num_predict": 512,
            },
        }
        try:
            r = requests.post(url, json=payload, timeout=60)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"Ollama request failed: {e}")
            raise RuntimeError(f"Ollama request failed as well: {e}")
        data = r.json()
        # Ollama returns {'response': '...'} for non-stream calls
        text = (data.get("response") or "").strip()
        if not text:
            # Some models include trailing whitespace or empty outputs on short prompts
            text = (data.get("done_reason") or "").strip()
        if not text:
            raise RuntimeError("Empty response from Ollama model")
        return text

    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Empty response from local model")
    return text



def _data_uri_from_bytes(b: bytes, mime: str = "audio/wav") -> str:
    return f"data:{mime};base64,{base64.b64encode(b).decode('utf-8')}"

def _data_uri_from_file(path: str | Path) -> str:
    path = Path(path)
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "audio/wav"
    return _data_uri_from_bytes(path.read_bytes(), mime=mime)

def _build_prompt_with_audio(transcript: str, entities: Iterable[str] | None) -> str:
    entities = list(entities or [])
    entity_bullets = "\n".join(f"- {e}" for e in entities) if entities else "(none)"
    return f"""
You are a careful transcription corrector.

Use the provided audio as the source of truth to:
- Fix mishearings (homophones, mispronunciations), spacing, casing, and obvious grammar.
- Do NOT invent content or change meaning; if the audio clearly differs from the text, follow the audio.
- Keep timestamps and speaker labels if present (e.g., "00:03:21", "Speaker 1:").
- Convert spoken punctuation words (like "comma", "period") to punctuation only when clearly intended.
- Keep acronyms uppercase (e.g., API, SQL).
- Numbers: keep as spoken unless clearly a standard numeric expression (dates, currency, measurements, SKUs).
- Keep style/tone; prefer minimal edits that improve clarity.
- If the language isn't English, correct in that language.
- If the audio is ambiguous for a segment, leave the original wording for that segment rather than guessing.

Entity normalization:
- If the text clearly refers to any of these entities, correct to EXACT spelling/case below.
- If uncertain, leave as-is (do not aggressively over-correct).

Entities:
{entity_bullets}

Transcript to correct:
<<<
{transcript.strip()}
>>>

Return ONLY the corrected transcript, nothing else.
""".strip()

def fix_transcript_audio(
    transcript: str,
    audio: bytes | str | Path,
    *,
    entities: list[str] | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    force_english: bool = False,
) -> str:
    """
    Corrects a given transcript USING the referenced audio as ground truth.
    `audio` may be:
      - bytes (raw audio)
      - str Path to a local file
      - str remote URL (http/https)
      - pathlib.Path to a local file

    Returns ONLY the corrected transcript (no extra text).
    """
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("transcript must be a non-empty string")

    # Build instructions
    prompt = _build_prompt_with_audio(transcript, entities)

    # Prepare the audio_url block:
    if isinstance(audio, (bytes, bytearray)):
        audio_url = _data_uri_from_bytes(audio)  # default mime wav
    else:
        # string or Path
        if isinstance(audio, Path) or (isinstance(audio, str) and os.path.isfile(str(audio))):
            audio_url = _data_uri_from_file(str(audio))
        else:
            # assume remote URL
            audio_url = str(audio)

    # Messages: strong system rule; optionally force English output if you want
    sys_msg = "You are a careful transcription corrector. Follow the user's rules exactly."
    if force_english:
        sys_msg += " ALWAYS reply in English (en-US), even if the audio or text suggests another language."

    messages = [
        {"role": "system", "content": sys_msg},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "audio_url", "audio_url": {"url": audio_url}},
                # optional final nudge after audio block:
                {"type": "text", "text": "Return ONLY the corrected transcript."},
            ],
        },
    ]

    # Use your audio server (OpenAI-compatible vLLM)
    resp = audio_client.chat.completions.create(
        model=model or "qwen2-audio-7b-instruct",
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Empty response from audio model")
    return text


# --- quick demo ---
if __name__ == "__main__":
    t0 = time.perf_counter()
    fixed = fix_transcript(
        "speeker one: at 10 30 we met with gray tail about retailed cloud.",
        entities=["G-Retail", "Retail Cloud", "Graytail Analytics", "Graytail"],
    )
    dt = (time.perf_counter() - t0) * 1000
    print(f"Latency: {dt:.1f} ms")
    print(fixed)
