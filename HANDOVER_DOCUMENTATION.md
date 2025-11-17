# 🎯 RAG Chatbot System - Handover Documentation

**Last Updated:** November 15, 2025  
**Version:** 1.0 (Development - Simple Parallel Architecture)  
**Status:** ✅ Stable & Optimized

---

## 1. Executive Summary

### What This System Does
A voice-enabled RAG (Retrieval Augmented Generation) chatbot that helps users discover beauty products through:
- 🎤 Voice interaction (audio input/output)
- 🔍 Semantic product search
- 🖼️ Visual canvas display
- ⚡ Sub-2-second response time

### Key Achievements
- **Latency**: ~2 seconds end-to-end (goal: <2s)
- **Accuracy**: Semantic search with 15 product retrieval
- **Audio**: Real-time bimodal streaming (text + audio)
- **Canvas**: Dynamic product display with visual UI

### Tech Stack
- **Framework**: Streamlit (Python 3.12)
- **LLM**: OpenAI GPT-4o-audio-preview (main), GPT-4o (canvas)
- **Embeddings**: OpenAI text-embedding-3-small
- **Vector Store**: NumPy-based in-memory index
- **Deployment**: Docker-ready, local/cloud compatible

---

## 2. System Architecture

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INTERACTION                         │
│              (Streamlit UI - app.py)                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                 PIPELINE HANDLER                            │
│             (pipeline.py - handle())                        │
│                                                             │
│   ┌───────────────────────────────────────────────────┐   │
│   │  handle_simple_parallel()                         │   │
│   │  - Simple & Fast Architecture                     │   │
│   └───────────────────────────────────────────────────┘   │
└───────────────┬───────────────────────┬─────────────────────┘
                │                       │
                ▼                       ▼
    ┌──────────────────────┐   ┌─────────────────────┐
    │   RAG TOOL           │   │   CHITCHAT SKIP     │
    │   (tools.py)         │   │   (heuristic)       │
    │                      │   └─────────────────────┘
    │ 1. Embed query       │
    │ 2. Vector search     │
    │ 3. Return top 15     │
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────────────────────────────┐
    │   MAIN LLM CALL                              │
    │   (llm.py - Direct OpenAI API)               │
    │                                              │
    │   Model: gpt-4o-audio-preview                │
    │   - Minimal prompt                           │
    │   - Max 200 tokens                           │
    │   - Streams text + audio (PCM16)             │
    └──────────┬───────────────────────────────────┘
               │
               ▼
    ┌──────────────────────────────────────────────┐
    │   CANVAS GENERATION                          │
    │   (canvas_agent.py)                          │
    │                                              │
    │   Model: gpt-4o (text-only, faster)          │
    │   - Generates UI spec (JSON)                 │
    │   - Display/Product/Comparison components    │
    └──────────┬───────────────────────────────────┘
               │
               ▼
    ┌──────────────────────────────────────────────┐
    │          RESPONSE ASSEMBLY                   │
    │                                              │
    │   - Text answer                              │
    │   - Audio (WAV base64)                       │
    │   - Canvas spec (JSON)                       │
    │   - Product recommendations                  │
    │   - Timing metrics                           │
    └──────────────────────────────────────────────┘
```

### Architecture Philosophy: "Simple Parallel"

**What it is:**
- Direct RAG tool execution (no pre-classification)
- Single LLM call with tool results
- Parallel canvas generation
- Minimal prompts for speed


**Parallel:**
- Faster (2s vs 5s+)
- Fewer failure points
- Easier to debug
- Lower cost (fewer LLM calls)

---

## 4. Core Components

### 4.1 `app.py` - Streamlit UI

**Purpose:** Web interface for user interaction

**Key Features:**
- Chat interface with message history
- Real-time streaming (text + audio)
- Canvas rendering (product cards)
- Performance metrics display
- Session management

**Main Functions:**
```python
initialize_pipeline()       # Loads vector index & knowledge base
initialize_session_state()  # Sets up session variables
render_message()           # Displays chat messages
render_canvas_spec()       # Renders product UI
main()                     # Main entry point
```

**Usage:**
```bash
streamlit run app.py
```

---

### 4.2 `pipeline.py` - Main Orchestrator

**Purpose:** Routes queries through RAG pipeline

**Key Method:**
```python
def handle_simple_parallel(user_q, stream_callback, clarification_context):
    """
    Simple Parallel Architecture:
    1. Check if chitchat (skip RAG if so)
    2. Execute RAG tool directly (product search)
    3. Make single LLM call with context
    4. Generate canvas spec
    5. Return response + audio + canvas
    """
```

**Timing Breakdown:**
- `tool_exec_ms`: RAG tool execution (~20-50ms)
- `llm_first_token_ms`: First token from LLM (~600-1200ms)
- `llm_total_ms`: Full LLM response (~1000-1500ms)
- `canvas_ms`: Canvas generation (~200-400ms)
- `e2e_ms`: Total end-to-end (~2000-2500ms)

---

### 4.3 `llm.py` - LLM Calls

**Purpose:** Interfaces with OpenAI API

**Key Functions:**

#### `llm_generate_with_tools()`
- Main LLM interaction
- Streams text + audio (PCM16)
- Handles tool calling (if needed)
- Returns: `(text, tool_results, elapsed, first_token_latency)`

#### Direct OpenAI Call (in pipeline.py)
```python
stream = openai_client.chat.completions.create(
    model="gpt-4o-audio-preview",
    messages=[...],
    modalities=["text", "audio"],
    audio={"voice": "alloy", "format": "pcm16"},
    max_tokens=200,
    temperature=0.3,
    stream=True,
)
```

**Audio Processing:**
- Receives PCM16 audio chunks
- Extracts transcript from audio deltas
- Converts to WAV for playback

---

### 4.4 `tools.py` - RAG Tool

**Purpose:** Product search via semantic similarity

**Main Tool:**
```python
product_knowledge_base_retriever(query: str) -> Dict:
    """
    1. Embed query (text-embedding-3-small)
    2. Search vector index (cosine similarity)
    3. Return top 15 products
    4. Include: title, brand, price, rating, features
    """
```

**Input:**
```json
{"query": "shampoo for dry hair"}
```

**Output:**
```json
{
  "success": true,
  "recommendations": [
    {
      "sku": "2905958",
      "title": "Scalp Revival Shampoo",
      "brand": "Briogeo",
      "price": 42.0,
      "rating": 4.4,
      "features": ["Charcoal", "Tea Tree Oil"],
      "score": 0.87
    },
    // ... 14 more products
  ]
}
```

---

### 4.5 `canvas_agent.py` - UI Generation

**Purpose:** Generates canvas specs for product display

**Model:** `gpt-4o` (text-only, faster than audio model)

**Canvas Components:**
1. **Display** - Shows 10+ products for generic queries
2. **Product** - Focuses on 1-2 specific products
3. **Comparison** - Side-by-side comparison (2 products)
4. **None** - No products to display

**Example Output:**
```json
{
  "component": "Display",
  "props": {
    "section_id": "F1-HAIRCARE",
    "highlighted": [
      {"sku": "2905958", "position": "A1"},
      {"sku": "1239789", "position": "A2"},
      {"sku": "2837060"}
    ]
  }
}
```

**Rules:**
- Generic queries ("I need shampoo") → Show 10+ products
- Specific queries ("matte red lipstick under $20") → Show 3-5
- Always use SKUs from RAG results (order matters)
- Never return "Options" component (clarifications disabled)

---

### 4.6 `config.py` - Configuration

**Key Settings:**

```python
# Models
MODEL_MAIN = "gpt-4o-audio-preview"  # Main LLM (audio)
MODEL_AUDIO = "gpt-4o-audio-preview" # Audio generation
MODEL_EMBED = "text-embedding-3-small" # Embeddings
MODEL_SMALL = "gpt-4o-mini"          # Small tasks

# Feature Flags
USE_SIMPLE_PARALLEL = True           # ✅ ENABLED (production)

# Retrieval
TOPK_RETRIEVE = 15                   # Top-K products to retrieve
TOPK_PASSAGES = 3                    # Top-K passages per product

# Caching
CACHE_COSINE_THRESHOLD = 0.85        # Semantic cache similarity
CACHE_TTL_SECONDS = 14 * 24 * 3600   # 14 days

# Logging
PIPELINE_LOG_LEVEL = INFO            # Can be DEBUG for verbose
```

**Environment Variables:**
```bash
OPENAI_API_KEY=sk-...                # Required
USE_SIMPLE_PARALLEL=true             # Feature flag
PIPELINE_LOG_LEVEL=INFO              # Logging level
```

---

### 4.7 `index.py` - Vector Store

**Purpose:** Manages product embeddings & search

**Key Class:**
```python
class EnhancedVectorIndex:
    def add_product_docs(docs: List[ProductDoc])
    def build()
    def search(query_embedding, top_k=15) -> List[Doc]
```

**Search Process:**
1. Query arrives: "shampoo for dry hair"
2. Embed query → `[0.023, -0.145, ...]` (1536 dims)
3. Compute cosine similarity with all products
4. Sort by score (descending)
5. Return top 15 matches

**Performance:**
- In-memory NumPy array (fast)
- Pre-computed embeddings (cached)
- ~20-50ms search time

---

## 5. Data Flow

### User Query: "I need shampoo for dry hair"

```
1. USER INPUT (app.py)
   "I need shampoo for dry hair"
   │
   ▼
2. PIPELINE (pipeline.py - handle_simple_parallel)
   │
   ├─ Chitchat check: "shampoo" → NOT chitchat
   │
   ▼
3. RAG TOOL (tools.py)
   │
   ├─ Embed query: [0.023, -0.145, ...] (1536 dims)
   ├─ Search index: cosine similarity
   ├─ Return top 15 products
   │  → Briogeo Scalp Revival (score: 0.87)
   │  → Olaplex No.4 Bond (score: 0.85)
   │  → ...
   │
   ▼
4. PROMPT BUILDING
   │
   ├─ System: "You are Sam, a beauty assistant..."
   ├─ User: "I need shampoo for dry hair"
   ├─ Context: [Top 3 products with details]
   │
   ▼
5. LLM CALL (llm.py → OpenAI API)
   │
   ├─ Model: gpt-4o-audio-preview
   ├─ Modalities: ["text", "audio"]
   ├─ Max tokens: 200
   ├─ Stream: True
   │
   ├─ Receives chunks:
   │  ├─ Text: "The Briogeo Scalp Revival..."
   │  ├─ Audio: <PCM16 data>
   │  └─ Transcript: "The Briogeo Scalp Revival..."
   │
   ▼
6. CANVAS GENERATION (canvas_agent.py)
   │
   ├─ Model: gpt-4o (text-only)
   ├─ Input: query + response + products
   ├─ Output: {"component": "Display", "props": {...}}
   │
   ▼
7. RESPONSE ASSEMBLY
   │
   ├─ Text: "The Briogeo Scalp Revival..."
   ├─ Audio: <WAV base64>
   ├─ Canvas: {"component": "Display", ...}
   ├─ Recommendations: [15 products]
   ├─ Timings: {tool_exec_ms: 25, llm_first_token_ms: 682, ...}
   │
   ▼
8. DISPLAY (app.py)
   │
   ├─ Render message (text)
   ├─ Play audio
   ├─ Render canvas (product cards)
   └─ Show timing metrics
```

---

## 6. Configuration

### 6.1 Required Setup

#### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 2. Set API Key
```bash
# Linux/Mac
export OPENAI_API_KEY='sk-your-key-here'

# Windows (PowerShell)
$env:OPENAI_API_KEY='sk-your-key-here'

# Or create .env file
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

#### 3. Verify Setup
```bash
python -c "import openai; print('✅ OpenAI installed')"
streamlit --version
```

---

### 6.2 Model Configuration

**To change models**, edit `rag_pipeline/config.py`:

```python
# Use GPT-4o Turbo instead
MODEL_MAIN = "gpt-4-turbo-preview"

# Use different embedding model
MODEL_EMBED = "text-embedding-3-large"

# Adjust retrieval count
TOPK_RETRIEVE = 20  # Return more products
```

**Cost Optimization:**
```python
# Reduce tokens for faster/cheaper responses
max_tokens = 100  # in pipeline.py, direct OpenAI call

# Use smaller model (loses audio)
MODEL_MAIN = "gpt-4o"  # No audio
```

---

### 6.3 Performance Tuning

#### Latency Reduction
```python
# pipeline.py - adjust max_tokens
max_tokens = 150  # Lower = faster, but may truncate

# config.py - reduce retrieval
TOPK_RETRIEVE = 10  # Fewer products = faster search

# canvas_agent.py - skip canvas for speed
# Comment out generate_canvas_spec() call
```

#### Accuracy Improvement
```python
# config.py - retrieve more products
TOPK_RETRIEVE = 20  # More products = better coverage

# pipeline.py - increase context window
# Include top 5 products instead of top 3
```

---
