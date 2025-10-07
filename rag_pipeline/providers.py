"""External provider clients (OpenAI, Ollama)."""

from __future__ import annotations

import os

openai_client = None

try:
    from openai import OpenAI

    if os.getenv("OPENAI_API_KEY"):
        openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    else:
        openai_client = None
        print("⚠️  WARNING: OPENAI_API_KEY not found in environment variables")
        print("Please set your OpenAI API key: export OPENAI_API_KEY='your-key-here'")

except ImportError as exc:
    raise SystemExit("This script needs the 'openai' Python package. Install with: pip install openai") from exc
except Exception as exc:  # pragma: no cover - defensive logging
    print(f"OpenAI initialization error: {exc}")
    print("Note: You can still run the script, but you'll need to set OPENAI_API_KEY")


try:
    import ollama  # type: ignore

    print("✅ Ollama client initialized for embeddings and small tasks")
except Exception as exc:  # pragma: no cover - defensive logging
    raise SystemExit("This script needs the 'ollama' Python package. Install with: pip install ollama") from exc


__all__ = ["openai_client", "ollama"]
