import json
with open("product.json", "r") as f:
    ENTITY_LIST = [i["title"] for i in json.load(f)["products"]]

import os
import time
from openai import OpenAI

# Point the OpenAI SDK to your local OpenAI-compatible server (e.g., vLLM) on :8000
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "qwen2.5-14b-instruct")  # must match your served model name

# fallback to local Ollama server
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")  # e.g., qwen2.5:7b-instruct


client = OpenAI(base_url=VLLM_BASE_URL, api_key='EMPTY')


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
            max_tokens=1024,
        )
    except Exception as e:
        logger.error(f"Local OpenAI-compatible request failed: {e}")
        logger.info("Falling back to Ollama...")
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
            logger.error(f"Ollama request failed: {e}")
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
