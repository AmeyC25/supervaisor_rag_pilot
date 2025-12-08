"""External provider clients using OpenAI-compatible (VLLM) endpoints."""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import certifi
import httpx
from openai import OpenAI
from .config import DEFAULT_OPENAI_BASE_URL, DEFAULT_VLLM_BASE_URL
logger = logging.getLogger(__name__)

_ssl_ca_bundle = certifi.where()
_default_api_key = os.getenv("OPENAI_API_KEY") or os.getenv("VLLM_API_KEY") or "EMPTY"
_default_base_url = DEFAULT_OPENAI_BASE_URL if os.getenv("OPENAI_API_KEY") else DEFAULT_VLLM_BASE_URL
_client_cache: Dict[str, OpenAI] = {}


def get_openai_client(base_url: Optional[str] = None) -> Optional[OpenAI]:
    """
    Return a cached OpenAI-compatible client for the given base URL.
    Falls back to OPENAI_BASE_URL/VLLM_BASE_URL when base_url is not provided.
    """
    cache_key = base_url or _default_base_url or "openai"
    if cache_key in _client_cache:
        return _client_cache[cache_key]

    if not _default_api_key and not base_url and not _default_base_url:
        print("OpenAI client not initialized; no API key or base URL found.")
        return None

    try:
        client = OpenAI(
            api_key=_default_api_key or "EMPTY",
            base_url=base_url or _default_base_url,
            http_client=httpx.Client(verify=_ssl_ca_bundle),
        )
        _client_cache[cache_key] = client
        print(f"OpenAI client initialized (base_url={base_url or _default_base_url}).")
        return client
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"OpenAI init error for base_url={base_url or _default_base_url}: {exc}")
        return None


openai_client = get_openai_client()

__all__ = ["openai_client", "get_openai_client"]
