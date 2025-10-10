# Enhanced RAG Chatbot with Context Reuse

An intelligent product recommendation chatbot powered by OpenAI's GPT models and a sophisticated RAG (Retrieval-Augmented Generation) pipeline.

## Features

- 🔍 **Smart Product Retrieval**: Tool-based architecture using OpenAI function calling
- 🧠 **Context Reuse**: Similarity-based caching to avoid redundant tool calls for similar queries
- 📊 **Semantic Classification**: NLP-powered category detection with continuation awareness
- 💾 **Persistent Embeddings**: Cached embeddings to speed up startup
- 🎯 **Dynamic Prompting**: Adapts LLM instructions based on available context
- 📈 **Conversation Memory**: Rolling summaries and turn-based memory management
- ⚡ **Streaming Responses**: Real-time token streaming with latency tracking

## Quick Start

### Option 1: Web UI (Recommended) 🌐

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="sk-..."
   ```

3. Launch the web interface:
   ```bash
   streamlit run app.py
   ```

4. Open your browser to http://localhost:8501

See [RUN_UI.md](./RUN_UI.md) for detailed UI documentation.

### Option 2: Command Line Interface

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="sk-..."
   ```

3. Launch the CLI:
   ```bash
   python3 rag_openai_main.py
   ```

The app automatically loads `product.json` into the vector index and falls back to `enhanced_knowledge_base.py` if the file is missing.

## Context Reuse Feature

The chatbot intelligently reuses previously fetched product contexts when you ask semantically similar follow-up questions:

```
You: "Show me shampoos for dry hair"
Bot: [Calls tool, fetches products, stores context]

You: "which is cheapest?"
Bot: [Reuses cached context, answers without calling tool]
```

See [CONTEXT_REUSE_IMPLEMENTATION.md](./CONTEXT_REUSE_IMPLEMENTATION.md) for detailed documentation.

## Architecture

- **Main LLM**: GPT-4o for complex reasoning and tool calling
- **Small LLM**: GPT-4o-mini for chitchat and simple queries
- **Embeddings**: text-embedding-3-small for semantic search
- **Vector Index**: In-memory index with cosine similarity
- **Caching**: Two-layer caching (semantic cache + context reuse)

## Configuration

Key settings in `rag_pipeline/config.py`:
- `MODEL_MAIN`: Primary model for complex queries
- `MODEL_SMALL`: Lightweight model for chitchat
- `CONTEXT_REUSE_SIM_THRESHOLD`: Similarity threshold for context reuse (default: 0.78)
- `CONTEXT_REUSE_RECENCY_SECONDS`: Max age for cached contexts (default: 15 minutes)
