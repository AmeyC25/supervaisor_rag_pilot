"""External provider clients (OpenAI, Ollama)."""

from __future__ import annotations

import os
import certifi
from openai import OpenAI

openai_client = None
ollama_client = None

try:
    # Get the path to the certifi certificate bundle
    ssl_ca_bundle = certifi.where()

    if os.getenv("OPENAI_API_KEY"):
        # Explicitly configure the httpx client that OpenAI uses
        # to ensure it uses the correct SSL certificates.
        import httpx
        custom_transport = httpx.AsyncHTTPTransport(verify=ssl_ca_bundle)
        
        openai_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            http_client=httpx.Client(verify=ssl_ca_bundle) # For synchronous calls if any
        )
        # Note: The above is a simplified way for recent openai versions.
        # A more direct approach for older versions might involve setting env vars,
        # but modern httpx-based clients are better configured this way.

        print("✅ OpenAI client initialized with custom SSL verification.")

    else:
        openai_client = None
        print("⚠️  WARNING: OPENAI_API_KEY not found in environment variables")
        print("Please set your OpenAI API key: export OPENAI_API_KEY='your-key-here'")

except ImportError as exc:
    raise SystemExit("This script needs the 'openai' and 'certifi' Python packages. Install with: pip install openai certifi") from exc
except Exception as exc:  # pragma: no cover - defensive logging
    print(f"❌ OpenAI initialization error: {exc}")
    print("Note: You can still run the script, but you'll need to set OPENAI_API_KEY")

# Initialize Ollama client (for local models like Llama 3.1 8B)
try:
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_client = OpenAI(
        base_url=f"{ollama_base_url}/v1",
        api_key="ollama"  # Ollama doesn't need a real API key
    )
    # Test if Ollama is available
    try:
        ollama_client.models.list()
        print(f"✅ Ollama client initialized at {ollama_base_url}")
    except Exception:
        print(f"⚠️  Ollama not available at {ollama_base_url}")
        print("   Install Ollama from https://ollama.ai and run: ollama serve")
        print("   Then pull the model: ollama pull llama3.1:8b")
        ollama_client = None
except Exception as exc:
    print(f"⚠️  Ollama initialization warning: {exc}")
    ollama_client = None


__all__ = ["openai_client", "ollama_client"]