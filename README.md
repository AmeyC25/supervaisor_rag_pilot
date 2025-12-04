# Store Voice + RAG API

FastAPI service that powers a multimodal store assistant: RAG over `product.json`, latency-focused voice I/O (STT + TTS), and UI canvas specs for a shopper frontend. The app entrypoint is `api/main.py`, served with Uvicorn (the same command is baked into `Dockerfile.api`).

**Highlights**
- Unified voice websocket (also supports text turns via `text_query`) with barge-in/cancel and live STT switching (`parakeet` NeMo, `elevenlabs`, or Whisper via RealtimeSTT).
- Retrieval-augmented generation backed by `rag_pipeline` (OpenAI or Ollama models, semantic cache, memory, product recommendation tool).
- Streaming TTS via Kokoro (`tts_stt/kokoro_tts.py`) with first-audio metrics; optional OpenAI audio completions when configured.
- Telemetry to `logs/interaction_logs.db` with REST endpoints for inspection/download.
- Embedding cache in `cache/` and product catalog in `product.json` (fallback demo knowledge base ships in `enhanced_knowledge_base.py`).

**Repository Map**
- `api/main.py` – FastAPI app, session management, REST + websocket endpoints, STT routing, TTS streaming, telemetry export.
- `api/helpers.py`, `api/utils.py`, `api/session_manager.py`, `api/schemas.py` – audio helpers, safe websocket sends, session lifecycle, Pydantic models, global app state.
- `rag_pipeline/` – RAG stack: embeddings/indexing, recommendation tool registry, LLM runners, canvas agent, memory/cache, prompts.
- `tts_stt/` – Kokoro TTS streamer and sentence chunker utilities.
- `telemetry/` – SQLite-backed event logger.
- `Dockerfile.api`, `docker-compose.yml`, `requirements.txt` – runtime images, compose setup, Python dependencies.

## Local Setup
- Prereqs: Python 3.10+ (GPU highly recommended for Parakeet/Whisper STT and Kokoro TTS), ffmpeg/PortAudio if you plan to capture microphone audio locally, and Ollama running if you use the default local models from `rag_pipeline/config.py`.
- Install deps
  ```bash
  python -m venv .venv
  source .venv/bin/activate  # Windows: .\.venv\Scripts\activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```
- Configure environment (either export or place in a `.env` file):
  - `OPENAI_API_KEY` - needed for OpenAI embeddings/audio completions and the canvas agent.
  - `HUGGINGFACE_HUB_TOKEN` - required to download the default Parakeet model (`nvidia/parakeet-tdt-0.6b-v2`) if not cached.
  - `ELEVENLABS_API_KEY` - enable ElevenLabs STT when `DEFAULT_STT=elevenlabs`.
  - `DEFAULT_STT` - `parakeet` (default), `elevenlabs`, or `whisper`.
  - `PARAKEET_MODEL_NAME` - override NeMo model name; defaults to `nvidia/parakeet-tdt-0.6b-v2`.
  - `MODEL_AUDIO`, `MODEL_CANVAS`, `MODEL_ROUTER`, `MODEL_CHITCHAT_CLASSIFIER`, `MODEL_MAIN`, `MODEL_EMBED`, `OLLAMA_HOST` - tune RAG/LLM models; defaults are set in `rag_pipeline/config.py`.
  - `PRESERVE_LOGS_ON_START=true` - keep existing SQLite telemetry between restarts.
  - `USE_HYBRID_RAG=true` - switch to the Qdrant-backed hybrid RAG (dense + sparse) from `Hybrid_RAG/`; requires Qdrant seeded via `python -m Hybrid_RAG.setup`.
  - `HYBRID_RAG_QDRANT_HOST`, `HYBRID_RAG_QDRANT_PORT`, `HYBRID_RAG_COLLECTION` - tune hybrid mode connectivity.
  - Standard extras like `HF_HUB_ENABLE_HF_TRANSFER` can speed up large HF downloads.
- Data: ensure `product.json` exists at repo root (used to build the vector index). If missing, a small built-in demo KB from `enhanced_knowledge_base.py` is used.
- Run locally
  ```bash
  uvicorn api.main:app --host 0.0.0.0 --port 8003 --reload
  # API available at http://localhost:8003
  ```

## Docker & Compose
- Build and run the API image (CUDA-enabled PyTorch base)
  ```bash
  docker build -f Dockerfile.api -t store-rag-api .
  docker run --rm --gpus all -p 8003:8003 --env-file .env store-rag-api
  ```
- Using compose (requests all visible GPUs, host network by default):
  ```bash
  docker compose up api
  ```
  Set `OPENAI_API_KEY` / `HUGGINGFACE_HUB_TOKEN` / `ELEVENLABS_API_KEY` in your shell or `.env` so they are forwarded into the container.

## API Surface
**Health & Sessions**
- `GET /healthz` → `{"status":"ok"}`.
- `POST /sessions` → `{"session_id":"<uuid>"}`; creates a new pipeline instance.
- `DELETE /sessions/{session_id}` → `{"deleted": true}`; 404 if missing.

**Chat**
- REST `/chat` is deprecated. Send text turns on the websocket using `{"type":"text_query","text":"..."}` (see Voice Websocket below).

**Telemetry**
- `GET /logs` – query params: `session_id`, `event_type`, `stage`, `limit` (max 1000), `offset`, `clear=true` to wipe the DB.
- `GET /logs/download` – `format=db|csv|xlsx` plus the same filters; streams a file (default SQLite DB). Logs stored at `logs/interaction_logs.db`.

**Voice Websocket**
- Endpoint: `ws://localhost:8003/ws/voice?session_id=<id>&stt_to_use=parakeet|elevenlabs|whisper`
- Headers supported: `X-Session-Id` (alternative to query), `X-STT-To-Use`.
- Client text packets (JSON):
  - `{"type":"text_query","text":"..."}`
  - `{"type":"context","text":"..."}` (stores context only)
  - `{"type":"cancel_tts"}` (barge-in)
  - `{"type":"stt_select","stt_to_use":"parakeet|elevenlabs|whisper"}`
- Client audio packets (binary):
  - 4-byte little-endian metadata length, UTF-8 JSON metadata (e.g. `{"sampleRate":16000}`), then raw PCM16LE audio. Audio is resampled to 16 kHz mono if needed.
- Server events include: `stt_selected`, `recording_start/stop`, `vad_start/stop`, `realtime_transcript` (whisper), `text_delta` (streamed chunks), `text_chunk` (full message), `canvas_update`, `audio_chunk` (base64 PCM/WAV), `assistant_transcript`, `turn_end`, `fullSentence`, `error`. Kokoro TTS streams audio chunks and respects `cancel_tts`.
- STT backends:
  - `parakeet` – lazy-loaded NeMo TDT model on GPU/CPU (`PARAKEET_MODEL_NAME`).
  - `whisper` – RealtimeSTT (faster-whisper) with realtime transcripts + final pass.
  - `elevenlabs` – ElevenLabs `scribe_v1` via API key.

## Pipeline Notes (rag_pipeline)
- Index: `EnhancedVectorIndex` builds embeddings (`MODEL_EMBED`, default `text-embedding-3-small`) from `product.json` and caches them under `cache/`.
- Tooling: `ProductKnowledgeBaseRetriever` wraps `ProductRecommendationSystem` to fetch/dedupe recs; `ProductDetailRefetch` refreshes a specific SKU when the user references prior items (comparisons/old vs new). Canvas payload tool is implicit (UI spec comes from `canvas_agent.generate_canvas_spec`).
- Flow (`EnhancedPipeline.handle_simple_parallel`):
  1. Router (`MODEL_ROUTER`) decides `chitchat` (no tools), `use_history`, `call_tool`, or `history_and_tool` (refresh old SKUs + new search). Router can pass `history_skus` to force refetch of referenced items.
  2. If needed, refetch history SKUs via `product_detail_refetch`, then run RAG search via `product_knowledge_base_retriever` with semantic cache + dedupe (fallback to cache/history when tools return nothing).
  3. Build assistant answer with `MODEL_AUDIO` (OpenAI audio if available, otherwise Ollama text) using the routed context source (`conversation`, `history`, `history_plus_tool`, `tool_call`).
  4. Generate canvas spec (`MODEL_CANVAS`) using the same context (recs, per-query results, history).
  5. Track memory, semantic cache, and telemetry per session.
- TTS: Kokoro streamer chunks text into WAV/PCM for low latency and logs TTFA metrics; OpenAI audio chunks are also forwarded if the model supports it.

## Observability & Data
- Logs: `logs/interaction_logs.db` (SQLite) – cleared on boot unless `PRESERVE_LOGS_ON_START=true`.
- Embedding cache: `cache/index_*.embeddings.pkl` – rebuilt when `product.json` changes; safe to delete to force regeneration.
- Product data: `product.json` (large catalog) – keep updated; `load_product_docs_from_json` normalizes categories/tags and builds store-location metadata for the canvas UI.

## Tips
- To switch STT defaults at runtime, set `DEFAULT_STT` before launch or send `stt_select` on the websocket.
- If using Ollama defaults (`MODEL_AUDIO=granite4:small-h`, `MODEL_CANVAS=gpt-oss:20b`, etc.), ensure an Ollama daemon is reachable at `OLLAMA_HOST`.
- For fresh starts in production, clear logs via `GET /logs?clear=true` and rebuild embeddings by removing `cache/index_*.embeddings.pkl`.
