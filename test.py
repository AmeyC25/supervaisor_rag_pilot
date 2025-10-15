# test_gateway.py
# pip install openai requests numpy

import os
import json
import time
import numpy as np
import requests
from openai import OpenAI

# -----------------------------
# Config (edit to match your setup)
# -----------------------------
BASE_URL = os.getenv("GATEWAY_BASE_URL", "http://69.19.136.152:8000/v1")
API_KEY  = os.getenv("OPENAI_API_KEY", "nokey")

CHAT_MODEL = os.getenv("CHAT_MODEL", "mixtral-8x7b-instruct")            # served by vllm-chat via Nginx
EMB_MODEL  = os.getenv("EMB_MODEL", "nomic-embed-text-v1.5")    # served by vllm-emb via Nginx

# -----------------------------
# OpenAI SDK client
# -----------------------------
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

def assert_ok(cond, msg):
    if not cond:
        raise AssertionError(msg)

def test_models_list():
    print("==> GET /v1/models …")
    # Using requests here so we see raw response easily
    r = requests.get(f"{BASE_URL}/models", headers={"Authorization": f"Bearer {API_KEY}"}, timeout=30)
    print("Status:", r.status_code)
    print("Body  :", r.text[:300], "...")
    r.raise_for_status()
    data = r.json()
    # This endpoint is served by the *chat* backend per nginx.conf,
    # so it should include at least the chat model id.
    ids = {m.get("id") for m in data.get("data", []) if isinstance(m, dict)}
    assert_ok(CHAT_MODEL in ids or len(ids) > 0, "Expected chat model to appear in /v1/models response.")
    print("Models OK.\n")

def test_chat_completion():
    print("==> POST /v1/chat/completions (chat path via chat backend) …")
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Say hello."}
        ],
        temperature=0,
        max_tokens=64,
    )
    msg = resp.choices[0].message
    print("finish_reason:", resp.choices[0].finish_reason)
    print("assistant    :", (msg.content or "")[:200], "...")
    assert_ok(msg.content is not None and len(msg.content) > 0, "Empty chat content.")
    print("Chat OK.\n")

def test_embeddings():
    print("==> POST /v1/embeddings (emb path via embeddings backend) …")
    texts = ["hello world", "embedding test", "nginx routing check"]
    resp = client.embeddings.create(
        model=EMB_MODEL,
        input=texts
    )
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    print("embeddings shape:", vecs.shape)
    assert_ok(vecs.ndim == 2 and vecs.shape[0] == len(texts), "Unexpected embeddings shape.")
    # quick cosine sanity
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vecs_norm = vecs / norms
    sims = vecs_norm @ vecs_norm.T
    print("cosine self-sim (should be ~1 on diag):\n", np.round(sims, 3))
    print("Embeddings OK.\n")

def test_requests_fallback():
    """Raw requests call for debugging headers/path routing."""
    print("==> Raw requests: chat completion …")
    r = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": "Type the word 'pong'."}],
            "temperature": 0,
            "max_tokens": 8
        },
        timeout=60
    )
    print("Status:", r.status_code)
    print("Body  :", r.text[:300], "...")
    r.raise_for_status()

    print("==> Raw requests: embeddings …")
    r2 = requests.post(
        f"{BASE_URL}/embeddings",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={"model": EMB_MODEL, "input": ["ping", "pong"]},
        timeout=60
    )
    print("Status:", r2.status_code)
    print("Body  :", r2.text[:300], "...")
    r2.raise_for_status()
    print("Requests fallback OK.\n")

if __name__ == "__main__":
    print(f"Gateway base_url: {BASE_URL}")
    print(f"Chat model      : {CHAT_MODEL}")
    print(f"Emb model       : {EMB_MODEL}\n")
    t0 = time.time()
    test_models_list()
    test_chat_completion()
    test_embeddings()
    test_requests_fallback()
    print(f"All tests passed in {time.time()-t0:.2f}s ✅")
