#!/usr/bin/env python3
# streamlit run streamlit_rag_tester.py
from __future__ import annotations

import asyncio
import base64
import json
from typing import Dict, Any, List, Generator, Optional, AsyncGenerator, Tuple
from urllib.parse import urlencode, quote_plus

import httpx
import streamlit as st
import websockets

import io
import numpy as np
import soundfile as sf

# -----------------------------
# Simple API helpers (sync HTTP)
# -----------------------------
def api_health(base_url: str) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/healthz"
    with httpx.Client(timeout=10) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.json()


def api_create_session(base_url: str) -> str:
    url = f"{base_url.rstrip('/')}/sessions"
    with httpx.Client(timeout=10) as client:
        r = client.post(url)
        r.raise_for_status()
        return r.json()["session_id"]


def api_delete_session(base_url: str, session_id: str) -> bool:
    url = f"{base_url.rstrip('/')}/sessions/{session_id}"
    with httpx.Client(timeout=10) as client:
        r = client.delete(url)
        if r.status_code == 404:
            return False
        r.raise_for_status()
        return True


def api_chat_sync(base_url: str, session_id: str, query: str) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat"
    headers = {"X-Session-Id": session_id}  # exact name matters
    payload = {"query": query}
    with httpx.Client(timeout=120) as client:
        r = client.post(url, json=payload, headers=headers)
        if r.status_code != 200:
            # surface server detail to UI
            raise RuntimeError(f"/chat {r.status_code}: {r.text}")
        return r.json()


# -----------------------------------------
# WebSocket helpers
# -----------------------------------------
def _to_ws_base(base_url: str) -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://") :].rstrip("/")
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://") :].rstrip("/")
    return "ws://" + base_url.rstrip("/")


# --------- Text WS (/ws/chat) ----------
async def ws_iter_tokens(
    base_url: str,
    session_id: str,
    query: str,
    pass_query_in_url: bool = True,
) -> AsyncGenerator[str, None]:
    """Yield text tokens as they arrive from /ws/chat."""
    ws_base = _to_ws_base(base_url)
    path = "/ws/chat"
    if pass_query_in_url:
        qs = urlencode({"session_id": session_id, "q": query}, quote_via=quote_plus)
    else:
        qs = urlencode({"session_id": session_id})
    ws_url = f"{ws_base}{path}?{qs}"

    headers = [("X-Session-Id", session_id)]

    async with websockets.connect(ws_url, additional_headers=headers, ping_interval=20, ping_timeout=20) as ws:
        if not pass_query_in_url:
            await ws.send(query)

        try:
            async for msg in ws:
                # Server sends plain text tokens for /ws/chat
                yield msg
        except websockets.exceptions.ConnectionClosedOK:
            return
        except websockets.exceptions.ConnectionClosedError as e:
            raise RuntimeError(f"WebSocket closed with error: {e}") from e


def stream_ws_once(
    base_url: str, session_id: str, query: str, pass_query_in_url: bool = True
) -> str:
    """Run the async generator to completion and return the concatenated text."""
    chunks: List[str] = []

    async def _runner():
        async for tok in ws_iter_tokens(base_url, session_id, query, pass_query_in_url):
            chunks.append(tok)
        return

    asyncio.run(_runner())
    return "".join(chunks)


# --------- Voice WS (/ws/voice) ----------
async def ws_voice_stream(
    base_url: str,
    session_id: str,
    audio_bytes: bytes,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Connect to /ws/voice, send audio_bytes as the first binary frame,
    and yield server JSON events:
      - {"type": "user_transcript", "data": str}
      - {"type": "text_chunk", "data": str}
      - {"type": "audio_chunk", "data": base64 str of WAV}
      - {"type": "assistant_transcript", "data": str}
      - {"type": "turn_end"}
    """
    ws_base = _to_ws_base(base_url)
    path = "/ws/voice"
    qs = urlencode({"session_id": session_id})
    ws_url = f"{ws_base}{path}?{qs}"

    headers = [("X-Session-Id", session_id)]

    async with websockets.connect(ws_url, additional_headers=headers, ping_interval=20, ping_timeout=20) as ws:
        # send the audio as the first frame (binary)
        await ws.send(audio_bytes)

        try:
            async for msg in ws:
                # Server sends JSON text messages (audio is base64 inside JSON)
                if isinstance(msg, (bytes, bytearray)):
                    # In case server ever sends binary text—treat as JSON-utf8
                    msg = msg.decode("utf-8", errors="ignore")
                try:
                    payload = json.loads(msg)
                except Exception:
                    # skip malformed
                    continue
                yield payload
        except websockets.exceptions.ConnectionClosedOK:
            return
        except websockets.exceptions.ConnectionClosedError as e:
            raise RuntimeError(f"Voice WebSocket closed with error: {e}") from e


# --------------- Streamlit UI ---------------
st.set_page_config(page_title="RAG Pipeline Tester", page_icon="🧪", layout="wide")

with st.sidebar:
    st.title("🧪 RAG Pipeline Tester")
    base_url = st.text_input("Base URL", value="http://localhost:8000")
    use_ws = st.toggle("Stream responses via WebSocket (/ws/chat)", value=True)
    pass_q_in_url = st.checkbox("Pass query in URL (WS)", value=True, help="If off, query is sent as the first frame")
    st.markdown("---")
    st.caption("Tip: run the API with a single worker while sessions live in memory:")
    st.code("uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1", language="bash")

    # Health check
    if st.button("Check /healthz"):
        try:
            h = api_health(base_url)
            st.success(f"Health: {h}")
        except Exception as e:
            st.error(f"Health check failed: {e}")

# Session state init
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user"/"assistant", "content": "..."}]
if "last_sync_json" not in st.session_state:
    st.session_state.last_sync_json = None

col1, col2, col3 = st.columns([1,1,1])
with col1:
    if st.button("➕ New session"):
        try:
            sid = api_create_session(base_url)
            st.session_state.session_id = sid
            st.session_state.messages = []
            st.session_state.last_sync_json = None
            st.success(f"Session created: {sid}")
        except Exception as e:
            st.error(f"Failed to create session: {e}")
with col2:
    if st.button("🧹 Clear chat"):
        st.session_state.messages = []
with col3:
    if st.button("🗑️ End session"):
        sid = st.session_state.session_id
        if not sid:
            st.info("No active session.")
        else:
            try:
                deleted = api_delete_session(base_url, sid)
                st.success(f"Deleted={deleted}")
            except Exception as e:
                st.error(f"Failed to delete: {e}")
            finally:
                st.session_state.session_id = None

# Show current session
st.markdown("### Session")
st.code(st.session_state.session_id or "— no session —")

# ---------------- Text Chat ----------------
st.markdown("### Chat")
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

prompt = st.chat_input("Type a message…")
if prompt:
    if not st.session_state.session_id:
        st.warning("Create a session first (➕ New session).")
    else:
        # append user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # assistant placeholder
        with st.chat_message("assistant"):
            placeholder = st.empty()

            if use_ws:
                # STREAM via WebSocket
                acc = []
                try:
                    # Run and update the placeholder live
                    async def _run_and_stream():
                        async for tok in ws_iter_tokens(base_url, st.session_state.session_id, prompt, pass_q_in_url):
                            acc.append(tok)
                            placeholder.markdown("".join(acc))

                    asyncio.run(_run_and_stream())
                except Exception as e:
                    placeholder.error(f"WS error: {e}")
                else:
                    full = "".join(acc) if acc else ""
                    if not full:
                        # Some servers only return a final answer without token stream — fall back to /chat
                        try:
                            resp = api_chat_sync(base_url, st.session_state.session_id, prompt)
                            full = resp.get("answer") or json.dumps(resp, indent=2, ensure_ascii=False)
                            placeholder.markdown(full)
                            st.session_state.last_sync_json = resp
                        except Exception as e:
                            placeholder.error(f"Fallback /chat failed: {e}")

                    st.session_state.messages.append({"role": "assistant", "content": full})

            else:
                # SYNC via /chat
                try:
                    resp = api_chat_sync(base_url, st.session_state.session_id, prompt)
                    text = resp.get("answer") or json.dumps(resp, indent=2, ensure_ascii=False)
                    placeholder.markdown(text)
                    st.session_state.messages.append({"role": "assistant", "content": text})
                    st.session_state.last_sync_json = resp
                except Exception as e:
                    placeholder.error(f"/chat error: {e}")

with st.expander("Last /chat JSON (sync mode or fallback)"):
    st.json(st.session_state.last_sync_json or {})

st.markdown("---")

# ---------------- Voice Chat ----------------
st.header("🎙️ Voice")
st.caption("Upload an audio clip to test `/ws/voice`. The app will stream back text + TTS audio chunks.")

# Voice controls
uploaded_audio = st.file_uploader("Audio file (wav/mp3/m4a/ogg)", type=["wav", "mp3", "m4a", "ogg"], accept_multiple_files=False)
do_stream_voice = st.button("Send to /ws/voice")

# Keep a rolling audio buffer in session_state
if "voice_pcm" not in st.session_state:
    st.session_state.voice_pcm = np.zeros((0,), dtype=np.float32)
if "voice_sr" not in st.session_state:
    st.session_state.voice_sr = None

if "voice_audio_buffer" not in st.session_state:
    st.session_state.voice_audio_buffer = bytearray()
if "voice_user_transcript" not in st.session_state:
    st.session_state.voice_user_transcript = ""
if "voice_assistant_text" not in st.session_state:
    st.session_state.voice_assistant_text = ""

if do_stream_voice:
    if not st.session_state.session_id:
        st.warning("Create a session first (➕ New session).")
    elif not uploaded_audio:
        st.warning("Please upload an audio file.")
    else:
        # Reset buffers for a new run
        st.session_state.voice_audio_buffer = bytearray()
        st.session_state.voice_user_transcript = ""
        st.session_state.voice_assistant_text = ""

        # UI placeholders
        col_a, col_b = st.columns([1,1])
        with col_a:
            user_t_ph = st.empty()
            asst_text_ph = st.empty()
        with col_b:
            audio_ph = st.empty()

        try:
            # read file bytes
            audio_bytes = uploaded_audio.read()

            async def _run_voice():
                async for ev in ws_voice_stream(base_url, st.session_state.session_id, audio_bytes):
                    etype = ev.get("type")
                    data = ev.get("data")

                    if etype == "user_transcript":
                        st.session_state.voice_user_transcript = data or ""
                        user_t_ph.markdown(f"**User transcript:** {st.session_state.voice_user_transcript}")

                    elif etype == "text_chunk":
                        st.session_state.voice_assistant_text += data or ""
                        asst_text_ph.markdown(f"**Assistant (streaming):** {st.session_state.voice_assistant_text}")

                    # elif etype == "audio_chunk":
                    #     # Append decoded WAV chunk to buffer and refresh the audio widget
                    #     try:
                    #         chunk_bytes = base64.b64decode(data)
                    #         st.session_state.voice_audio_buffer.extend(chunk_bytes)
                    #         # NOTE: Streamlit can't 'continue' a playing audio; this re-renders the full buffer.
                    #         audio_ph.audio(bytes(st.session_state.voice_audio_buffer), format="audio/wav")
                    #     except Exception:
                    #         pass
                    
                    # inside the ws_voice_stream consumer:
                    elif etype == "audio_chunk":
                        try:
                            raw = base64.b64decode(data)
                            # decode the mini-WAV into float32 PCM
                            with io.BytesIO(raw) as bio:
                                samples, sr = sf.read(bio, dtype="float32", always_2d=False)
                            # ensure mono float32 1-D
                            if samples.ndim == 2:
                                samples = samples.mean(axis=1).astype("float32")
                            if st.session_state.voice_sr is None:
                                st.session_state.voice_sr = sr
                            # (optional) if sr differs, resample here

                            # append PCM
                            st.session_state.voice_pcm = np.concatenate([st.session_state.voice_pcm, samples])

                            # re-encode ONE valid WAV so Streamlit can play it
                            out = io.BytesIO()
                            sf.write(out, st.session_state.voice_pcm, st.session_state.voice_sr, format="WAV")
                            audio_ph.audio(out.getvalue(), format="audio/wav")
                        except Exception:
                            pass

                    elif etype == "assistant_transcript":
                        st.session_state.voice_assistant_text = data or st.session_state.voice_assistant_text
                        asst_text_ph.markdown(f"**Assistant (final):** {st.session_state.voice_assistant_text}")

                    elif etype == "turn_end":
                        # finalize UI; break the loop
                        break

            asyncio.run(_run_voice())

        except Exception as e:
            st.error(f"Voice WS error: {e}")

st.caption("Note: audio chunks are concatenated WAV frames for quick preview. For production-grade playback, consider muxing chunks or using a MediaSource-based frontend.")
st.markdown("---")

st.caption("Note: if your API runs with --reload or multiple workers, in-memory sessions may be lost between requests. Use a single worker or back SessionStore with Redis.")
