#!/usr/bin/env python3
"""
Test client for the RAG Pipeline API server.

Covers:
  - GET  /healthz
  - POST /sessions
  - POST /chat (with X-Session-Id)
  - WS   /ws/chat (with header X-Session-Id and query 'q', or sending first frame)
  - DELETE /sessions/{session_id}

Usage:
  python test_rag_api.py --base-url http://localhost:8000 --query "What laptops do you recommend?"

Install deps:
  pip install httpx websockets
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any, Dict

import httpx
import websockets
from websockets import connect as ws_connect


async def check_health(base_url: str) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/healthz"
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(url)
        r.raise_for_status()
        data = r.json()
        print("✅ /healthz:", data)
        return data


async def create_session(base_url: str) -> str:
    url = f"{base_url.rstrip('/')}/sessions"
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.post(url)
        r.raise_for_status()
        data = r.json()
        session_id = data["session_id"]
        print("✅ /sessions created:", session_id)
        return session_id


async def delete_session(base_url: str, session_id: str) -> None:
    url = f"{base_url.rstrip('/')}/sessions/{session_id}"
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.delete(url)
        if r.status_code == 404:
            print("ℹ️  /sessions delete: already gone (404)")
            return
        r.raise_for_status()
        print("✅ /sessions deleted:", session_id)


async def chat_sync(base_url: str, session_id: str, query: str) -> Dict[str, Any]:
    """
    Calls POST /chat with JSON body {"query": "..."} and header X-Session-Id.
    The server expects the header name exactly as 'X-Session-Id' (no underscore conversion).
    """
    url = f"{base_url.rstrip('/')}/chat"
    payload = {"query": query}
    headers = {"X-Session-Id": session_id}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, json=payload, headers=headers)
        r.raise_for_status()
        return r.json()


async def chat_stream_ws(
    base_url: str,
    session_id: str,
    query: str,
    pass_query_in_url: bool = True,
) -> str:
    """
    Connects to /ws/chat and streams tokens as they arrive.
    - The server requires either:
        * a 'q' query param OR
        * sending the first text frame as the query
      AND an X-Session-Id (header or 'session_id' query param).
    """
    # Normalize base URL to ws/wss
    if base_url.startswith("https://"):
        ws_base = "wss://" + base_url[len("https://") :].rstrip("/")
    elif base_url.startswith("http://"):
        ws_base = "ws://" + base_url[len("http://") :].rstrip("/")
    else:
        # Assume raw host includes scheme-less; default to ws
        ws_base = "ws://" + base_url.rstrip("/")

    # Build websocket URL
    if pass_query_in_url:
        # Provide both session_id and q in the URL (properly encoded)
        from urllib.parse import urlencode, quote_plus
        qs = urlencode({"session_id": session_id, "q": query}, quote_via=quote_plus)
        ws_url = f"{ws_base}/ws/chat?{qs}"
    else:
        # Put only session_id in URL; send the query as the first text frame
        from urllib.parse import urlencode

        qs = urlencode({"session_id": session_id})
        ws_url = f"{ws_base}/ws/chat?{qs}"

    # Provide header form too (server accepts header OR query param for session id)
    headers = [("X-Session-Id", session_id)]

    print(f"🔌 Connecting WS: {ws_url}")
    aggregated = []

    async with ws_connect(ws_url, additional_headers=headers, ping_interval=20, ping_timeout=20) as ws:
        if not pass_query_in_url:
            # Send the query as the first frame (server will treat it as query)
            await ws.send(query)

        try:
            async for message in ws:
                print(f"\n🪪 Received WS message chunk ({len(message)} bytes):")
                # The server streams raw text tokens; accumulate and show.
                aggregated.append(message)
                sys.stdout.write(message)
                sys.stdout.flush()
        except websockets.exceptions.ConnectionClosedOK:
            # Normal close
            pass
        except websockets.exceptions.ConnectionClosedError as e:
            print(f"\n⚠️  WebSocket closed with error: {e}")

    print("\n✅ WS stream finished.")
    return "".join(aggregated)


async def main():
    parser = argparse.ArgumentParser(description="Test RAG Pipeline API server")
    parser.add_argument("--base-url", default="http://localhost:8000", help="Server base URL")
    parser.add_argument("--query", default="Tell me about the featured products.", help="Query to send")
    parser.add_argument("--skip-ws", action="store_true", help="Skip WebSocket test")
    parser.add_argument("--skip-sync", action="store_true", help="Skip sync /chat test")
    parser.add_argument("--keep-session", action="store_true", help="Do not delete session at the end")
    args = parser.parse_args()

    # 1) /healthz
    await check_health(args.base_url)

    # 2) POST /sessions
    session_id = await create_session(args.base_url)

    try:
        # 3) POST /chat (sync)
        if not args.skip_sync:
            # We only care about the streamed text; skip printing the sync JSON
            await chat_sync(args.base_url, session_id, args.query)

        # 4) WS /ws/chat (streaming)
        if not args.skip_ws:
            # Try both modes for completeness:
            print("\n--- WebSocket stream (query param mode) ---")
            await chat_stream_ws(args.base_url, session_id, args.query, pass_query_in_url=True)
    finally:
        if not args.keep_session:
            # 5) DELETE /sessions/{id}
            await delete_session(args.base_url, session_id)
        else:
            print("ℹ️  Keeping session:", session_id)


if __name__ == "__main__":
    asyncio.run(main())
