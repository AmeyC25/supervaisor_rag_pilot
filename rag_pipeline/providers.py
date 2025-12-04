"""External provider clients (OpenAI + Ollama async wrapper)."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import certifi
from openai import OpenAI
import ollama

logger = logging.getLogger(__name__)

openai_client = None
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# OpenAI client (kept for final responses / audio)
try:
    ssl_ca_bundle = certifi.where()
    if os.getenv("OPENAI_API_KEY"):
        import httpx

        openai_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            http_client=httpx.Client(verify=ssl_ca_bundle),
        )
        print("✅ OpenAI client initialized.")
    else:
        print("⚠️  OPENAI_API_KEY not found; OpenAI features disabled.")
except Exception as exc:
    print(f"⚠️ OpenAI init error: {exc}")
    openai_client = None

def run_ollama_chat(
    model: str,
    messages: list,
    *,
    temperature: float = 0.0,
    num_predict: int = 128,
    timeout: float = 3.0,
    format: str | None = None,
    options: dict | None = None,
) -> str:
    """
    Thin wrapper for fast non-thinking chats using Ollama AsyncClient with timeout.
    Safe to call from sync code (spins a short-lived event loop if needed).
    """
    if "gpt-oss" in model:
        think = "low"
    else:
        think = False
    print("ollama_chat model=%s think=%s" % (model, think))
    opts = {"temperature": temperature, "num_predict": num_predict}
    if options:
        opts.update(options)

    async def _run() -> str:
        try:
            t0 = time.perf_counter()
            client = ollama.AsyncClient(host=OLLAMA_HOST)
            try:
                resp = await asyncio.wait_for(
                    client.chat(
                        model=model,
                        messages=messages,
                        options=opts,
                        think=think,
                        format=format,
                        stream=False,
                    ),
                    timeout=timeout,
                )
            finally:
                # Clean up client if a close/async close method exists
                close_fn = getattr(client, "aclose", None) or getattr(client, "close", None)
                if close_fn:
                    try:
                        if asyncio.iscoroutinefunction(close_fn):
                            await close_fn()
                        else:
                            close_fn()
                    except Exception:
                        pass
            logger.info("ollama_chat model=%s time=%.2fs", model, time.perf_counter() - t0)
        except asyncio.TimeoutError:
            logger.warning("ollama_chat_timeout model=%s timeout=%.1fs", model, timeout)
            return ""
        except Exception as exc:  # pragma: no cover - network failures
            logger.warning("ollama_chat_failed model=%s error=%s", model, exc)
            return ""
        # resp can be a dict or an object with .message
        if isinstance(resp, dict):
            msg = resp.get("message") or {}
            if isinstance(msg, dict):
                return msg.get("content", "") or ""
        if hasattr(resp, "message"):
            msg = getattr(resp, "message", None)
            if isinstance(msg, dict):
                return msg.get("content", "") or ""
            content = getattr(msg, "content", None)
            if isinstance(content, str):
                return content
        return ""

    def _run_with_fresh_loop() -> str:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(_run())
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    try:
        return asyncio.run(_run())
    except RuntimeError:
        # If already inside an event loop, run on a fresh dedicated loop
        return _run_with_fresh_loop()


def run_ollama_chat_stream(
    model: str,
    messages: list,
    *,
    temperature: float = 0.0,
    num_predict: int = 128,
    timeout: float = 12.0,
    options: dict | None = None,
):
    """
    Blocking stream generator for Ollama chat responses (yields text deltas).
    Uses synchronous client to avoid event-loop juggling.
    """
    opts = {"temperature": temperature, "num_predict": num_predict}
    if options:
        opts.update(options)

    try:
        client = ollama.Client(host=OLLAMA_HOST)
        stream = client.chat(
            model=model,
            messages=messages,
            options=opts,
            stream=True,
        )
        for chunk in stream:
            try:
                msg = chunk.get("message") or {}
                delta = msg.get("content") or ""
                if delta:
                    yield delta
            except Exception:
                logger.debug("ollama_stream_chunk_error", exc_info=True)
                continue
    except Exception as exc:
        logger.warning("ollama_chat_stream_failed model=%s error=%s", model, exc)
        return


__all__ = ["openai_client", "run_ollama_chat", "run_ollama_chat_stream"]
