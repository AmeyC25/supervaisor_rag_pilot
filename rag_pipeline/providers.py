"""External provider clients (OpenAI)."""

from __future__ import annotations

import os
import certifi
from openai import OpenAI

openai_client = None

try:
    # Get the path to the certifi certificate bundle
    ssl_ca_bundle = certifi.where()

    if os.getenv("OPENAI_API_KEY"):
        # Explicitly configure the httpx client that OpenAI uses
        # to ensure it uses the correct SSL certificates.
        import httpx
        
        openai_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            http_client=httpx.Client(verify=ssl_ca_bundle)
        )

        print("✅ OpenAI client initialized with custom SSL verification.")

    else:
        openai_client = None
        print("⚠️  WARNING: OPENAI_API_KEY not found in environment variables")
        print("Please set your OpenAI API key: export OPENAI_API_KEY='your-key-here'")

except ImportError as exc:
    raise SystemExit("This script needs the 'openai' and 'certifi' Python packages. Install with: pip install openai certifi") from exc
except Exception as exc:
    print(f"❌ OpenAI initialization error: {exc}")
    print("Note: You can still run the script, but you'll need to set OPENAI_API_KEY")

__all__ = ["openai_client"]