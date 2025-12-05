# Store Voice + RAG – Architecture Guide

This document explains how the system is structured and how a user query flows through the stack.

## High-Level Components
- **API layer (`api/`)**: FastAPI app (`api/main.py`) that exposes REST and a unified voice websocket. Manages sessions, STT selection, TTS streaming, and telemetry.
- **RAG pipeline (`rag_pipeline/`)**: Retrieval + generation logic (`pipeline.py`), recommendation tools (`tools.py`), memory/cache, prompts, and canvas agent.
- **Recommendations (`ProductRecommendationSystem`)**: Local embedding + heuristic search over `product.json`, with optional OpenAI re-ranking.
- **Canvas agent (`rag_pipeline/canvas_agent.py`)**: Calls an LLM to choose a UI component spec based on RAG output + conversation context.
- **Telemetry (`telemetry/`)**: SQLite-backed event logger; accessible via `/logs` endpoints.
- **TTS/STT (`tts_stt/`)**: Kokoro TTS streaming; STT backends for Parakeet/Whisper/ElevenLabs.

## Query Flow (text or voice)
1. **Session**: A session holds its own `EnhancedPipeline`, `Memory`, and `SemanticCache`.
2. **Routing** (`EnhancedPipeline._route_tool_or_history`):
   - Decisions: `chitchat`, `use_history`, `call_tool`, `history_and_tool`.
   - Router inspects recent tool contexts and RAG history. It can emit `history_skus` for comparisons and must obey the “similar to X” rule: if X is in history, build tool queries from X’s features; otherwise use X literally.
   - Routing prompt also handles combine cases (old + new) and decides whether to reuse history or fetch fresh context.
3. **Tooling**:
   - If `history_skus` are present, `product_detail_refetch` refreshes those SKUs.
   - `product_knowledge_base_retriever` searches for new items; semantic cache/dedupe applied.
   - Fallback to recent history if tools return nothing.
4. **Answering**:
   - Main LLM (`MODEL_RESPONSE`) uses `product_system_prompt` with context source (`conversation`, `history`, `history_plus_tool`, `tool_call`).
   - Chitchat bypasses tools entirely.
5. **Canvas**:
   - `canvas_agent.generate_canvas_spec` builds a JSON UI spec based on recommendations, per-query results, history, and the assistant’s spoken response.
6. **Memory/Telemetry**:
   - Conversation history, tool snapshots, and recent RAG results are stored; events are logged at each stage.

## Key Files
- `api/main.py`: FastAPI app, websocket/REST, session factory, STT routing, TTS streaming.
- `rag_pipeline/pipeline.py`: Core flow, router, tool execution, LLM calls, canvas generation.
- `rag_pipeline/tools.py`: Tool registry, `product_knowledge_base_retriever`, `product_detail_refetch`.
- `rag_pipeline/prompts.py`: System/user prompt builders for chitchat, product answering, and canvas agent.
- `rag_pipeline/recommendation_system.py`: Product search, embedding index, optional AI re-rank.
- `rag_pipeline/memory.py`, `cache.py`: Per-session state and semantic cache.
- `rag_pipeline/canvas_agent.py`: LLM call to produce UI component spec.
- `telemetry/`: Event logger and `/logs` export endpoints.

## Models & Config
Model choices and timeouts are in `rag_pipeline/config.py`:
- `MODEL_RESPONSE` (final answering), `MODEL_ROUTER` (routing), `MODEL_CANVAS` (UI agent), `MODEL_EMBED` (embeddings), plus timeouts.
- Ollama defaults (granite/gpt-oss) are used when OpenAI keys are absent; OpenAI is preferred when available (for audio + canvas).

## Common Behaviors
- **Chitchat**: Router returns `chitchat`; pipeline replies with a brief chitchat prompt, no tools.
- **History reuse**: `use_history` reuses last tool context; `history_and_tool` refreshes history SKUs then runs a new search.
- **Similar products**: If the user asks for “similar to X” and X is in history, tool queries are built from X’s features/attributes; otherwise use the literal product name.
- **Comparisons**: Router can emit `history_skus`; pipeline refetches those SKUs before new search to align contexts.
- **Caching**: RAG tool calls are cached (`_rag_cache_key`); deduping by SKU/title; falls back to recent RAG results on empty tool output.
- **Telemetry**: Every stage logs to SQLite via `telemetry/event_logger` (pipeline_entry, router, tool calls, canvas, pipeline_complete).
- **Memory**: Conversation turns and recent tool contexts are stored per category; history queue length is configurable (`HISTORY_QUEUE_LENGTH`).

## Diagrams

### Component Overview
```mermaid
graph LR
    Client["Client (voice/text)"]
    API["FastAPI / WebSocket<br/>api/main.py"]
    Sessions["Session Store"]
    Telemetry["Telemetry DB<br/>telemetry/"]
    Pipeline["EnhancedPipeline<br/>rag_pipeline/pipeline.py"]
    Router["Router<br/>MODEL_ROUTER"]
    Tools["Tool Executor<br/>PKB Retriever / Detail Refetch"]
    Recs["ProductRecommendationSystem"]
    Catalog[(product.json)]
    Cache[(Embeddings / semantic cache)]
    Memory["Memory + SemanticCache"]
    LLM["Answer LLM<br/>MODEL_RESPONSE"]
    Canvas["Canvas Agent<br/>MODEL_CANVAS"]
    STT["STT Backends<br/>Parakeet / Whisper / ElevenLabs"]
    TTS["TTS<br/>Kokoro or OpenAI audio"]
    UI["Canvas Spec JSON"]
    Audio["TTS Stream"]

    Client -->|WS/REST| API
    Client -->|Audio/Text| API
    API --> Sessions
    API --> Telemetry
    Sessions --> Pipeline
    Pipeline --> Router
    Router --> Tools
    Tools --> Recs
    Recs --> Catalog
    Recs --> Cache
    Pipeline --> Memory
    Pipeline --> LLM
    Pipeline --> Canvas
    API --> STT
    STT --> API
    API --> TTS
    TTS --> Audio
    Canvas --> UI
    LLM --> UI
    API --> Audio
    Memory --> Pipeline

```

### Request Sequence (Decision + Tooling)
```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as FastAPI / WS
    participant Router as Router (MODEL_ROUTER)
    participant Tools as Tool Exec
    participant Recs as RecSys
    participant LLM as MODEL_RESPONSE
    participant Canvas as MODEL_CANVAS

    Client->>API: Send text/voice turn
    API->>Router: Route with recent tool context + RAG history
    Router-->>API: decision (chitchat | use_history | call_tool | history_and_tool) + params/history_skus/similar-X hint

    alt decision == chitchat
        API->>LLM: chitchat prompt (no tools)
        LLM-->>API: short response (stream)
    else decision == use_history
        API->>API: reuse recent tool context (no tool call)
    else decision includes history_skus
        API->>Tools: product_detail_refetch(skus)
        Tools->>Recs: fetch product(s)
        Recs-->>Tools: product payloads
    end

    alt decision == call_tool or history_and_tool
        API->>Tools: product_knowledge_base_retriever(query/queries)\n(similar-X: features if in history else name)
        Tools->>Recs: recommendations
        Recs-->>Tools: rec list
        Tools-->>API: recs + per_query_results
    end

    API->>LLM: product_system_prompt + context_source + recs/history
    LLM-->>API: answer (stream)
    API->>Canvas: build canvas spec (recs + history + context_source)
    Canvas-->>API: JSON component/props
    API-->>Client: answer stream + canvas_update + audio (TTS)
```

## Running & Observability
- Start locally: `uvicorn api.main:app --host 0.0.0.0 --port 8003 --reload`.
- Voice websocket: `/ws/voice?session_id=...&stt_to_use=parakeet|elevenlabs|whisper`.
- Logs: `GET /logs` or `GET /logs/download` (db/csv/xlsx). Database at `logs/interaction_logs.db`.

## Extending
- Add tools: implement `Tool`, register in `rag_pipeline/tools.py`, and add dependencies via `tool_registry.add_tool_dependencies`.
- Adjust prompts: see `rag_pipeline/prompts.py` and router instructions in `rag_pipeline/pipeline.py`.
- Swap models: set env vars overriding `MODEL_*` in `rag_pipeline/config.py`; ensure Ollama/OpenAI availability.

## Text Diagrams (for quick reference)

### Component Map (ASCII)
```
[Client (voice/text)]
        |
        v
 [FastAPI / WS] ---+---> [Session Store]
        |          |
        |          +---> [Telemetry DB]
        v
[EnhancedPipeline] --calls--> [Router MODEL_ROUTER]
        |                     |
        |                     v
        |                [Tool Executor]
        |                     |
        |         +-----------+-----------+
        |         |                       |
        v         v                       v
   [Memory]   [PKB Retriever]      [Detail Refetch]
        |         |                       |
        |         +------> [RecSys + product.json]
        v
[LLM MODEL_RESPONSE] ---> answer stream
        |
        v
[Canvas Agent MODEL_CANVAS] ---> canvas spec JSON
        |
        v
[Client UI + TTS stream]
```

### Request Flow (ASCII)
```
1. Client -> API: send text/voice turn
2. API -> Router: include recent tool contexts + RAG history
3. Router -> API: decision {chitchat|use_history|call_tool|history_and_tool}, params, history_skus
4a. If chitchat: API -> LLM (chitchat prompt) -> answer
4b. If history_skus: API -> detail_refetch(skus) -> refresh old items
5. If call_tool/history_and_tool: API -> PKB retriever(query/queries)
6. API combines history + new recs (dedupe/cache/fallback)
7. API -> LLM (product prompt with context_source) -> streamed answer
8. API -> Canvas agent -> JSON component/props
9. API -> Client: answer stream + canvas_update (+ audio)
```
