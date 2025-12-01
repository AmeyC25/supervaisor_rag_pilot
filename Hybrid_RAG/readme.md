
# Hybrid RAG System

A production-ready, sub-700ms hybrid RAG system with local vector database, intelligent filter extraction, and memory management.

## Features

- **Hybrid Search**: Combines dense semantic vectors + sparse keyword vectors with metadata filtering  
- **Intelligent Filter Extraction**: Uses LLM to parse natural language into structured filters  
- **Memory Management**: Maintains conversation state across queries  
- **Fast Performance**: <700ms end-to-end latency on modern hardware  
- **Fine-tuning Support**: Domain-specific filter extraction model  
- **Local Deployment**: No cloud dependencies, runs entirely offline  

---

## Architecture

```text
User Query → [Parallel Processing]
  ├─→ Embedding Generation (50ms)
  │   ├─ Dense: all-MiniLM-L6-v2
  │   └─ Sparse: SPLADE
  ├─→ Filter Extraction (150-300ms)
  │   └─ LLM (llama3.2:1b) + Memory
  └─→ Hybrid Search (100ms)
      └─ Qdrant (Dense + Sparse + Metadata)
  → Response Aggregation
```

---

## Requirements

- Python 3.11+
- 16GB RAM minimum
- 6+ CPU cores
- GPU recommended (RTX 3060 12GB+ for <300ms latency)
- Docker (for Qdrant)

---

## Installation

```bash
# Create virtual environment
uv venv --python 3.11
source .venv/bin/activate  # Linux/Mac
# or .venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Detailed Setup

```bash
# 1. Start Qdrant vector database
docker run -d -p 6333:6333 qdrant/qdrant

# 2. Pull Ollama model (first run will be slow)
ollama pull llama3.2:1b

# 3. Initialize sample data
python setup.py

# 4. Start API server
python main.py
```

The API will be available at `http://localhost:8000`.

---

## API Usage

### Search Endpoint

```http
POST /search
Content-Type: application/json
```

```json
{
  "query": "Show me electronics under $50",
  "conversation_id": "user_123",
  "top_k": 10
}
```

### Response

```json
[
  {
    "id": "1",
    "content": "Wireless headphones",
    "score": 0.033,
    "metadata": {
      "price": 45,
      "category": "electronics",
      "brand": "AudioTech"
    }
  }
]
```

### Health Check

```http
GET /health
```

---

## Testing

```bash
# Automated test scenario
python test_client.py

# Quick synchronous test
python quick_test.py
```

---

## Fine-tuning Filter Extraction Model

The default model works well but may hallucinate. Fine-tune for your domain:

### 1. Prepare Training Data

```jsonl
{"query": "Show me electronics under $50", "filters": [{"field":"category","op":"eq","value":"electronics"},{"field":"price","op":"lt","value":50}]}
{"query": "Clear all filters", "filters": []}
```

### 2. Train Model

```bash
# Download base model
huggingface-cli download meta-llama/llama-3.2-1b-instruct --local-dir ./llama-3.2-1b-instruct

# Fine-tune (CPU: ~30min, GPU: ~5min)
python fine_tune_filters.py --model-path ./llama-3.2-1b-instruct --epochs 10 --output-dir ./filter-lora

# Convert to Ollama
# Create Modelfile and run:
ollama create filter-model -f Modelfile
```

### 3. Update System

In `filter_extractor.py`, change:

```python
self.model = "filter-model"  # Your fine-tuned model
```

---

## File Structure

```text
hybrid-rag/
├── main.py                     # FastAPI server
├── rag_engine.py               # Orchestration logic
├── vector_store.py             # Qdrant interface
├── filter_extractor.py         # LLM filter extraction
├── memory.py                   # SQLite conversation memory
├── models.py                   # Pydantic schemas
├── setup.py                    # Database initialization
├── test_client.py              # Async test client
├── quick_test.py               # Sync test script
├── fine_tune_filters_peft.py   # Fine-tuning script
├── filter_training_dataset.jsonl  # Training data
├── requirements.txt
├── memory.db                   # SQLite database
└── README.md
```

---

## Performance Benchmarks

| Component          | Latency      | Notes                          |
|--------------------|-------------|--------------------------------|
| Embedding          | 50–80ms     | all-MiniLM-L6-v2 (CPU)         |
| Qdrant Search      | 50–100ms    | Hybrid dense + sparse          |
| Filter Extraction  | 150–300ms   | llama3.2:1b (4-bit)           |
| **Total Latency**  | 300–500ms   | GPU accelerated                |
| **Memory Usage**   | ~2GB        | Model + index loaded          |

Target: **<700ms** — achievable with localhost deployment and 16GB+ RAM.

---

## Troubleshooting

### Error: `Model path does not exist`

**Solution**: Download GGUF manually from Hugging Face:

```bash
# Visit: https://huggingface.co/bartowski/llama-3.2-1B-Instruct-GGUF
# Download: llama-3.2-1b-instruct-q4_0.gguf
# Place in project directory
```

---

### Error: `"Array value detected"` or Qdrant validation errors

**Root cause**: LLM outputs malformed JSON like `["electronics"]` instead of `"electronics"`.

**Immediate fix**:

```bash
# Clear corrupted memory
python -c "import aiosqlite, asyncio; asyncio.run(aiosqlite.connect('memory.db').execute('DELETE FROM conversations'))"
```

**Permanent fix**: Add validation in `filter_extractor.py`:

```python
def validate_filter_value(field: str, value: Any) -> Any:
    if isinstance(value, list):
        return value[0] if value else ""
    return value
```

---

### Error: Filters not resetting

**Solution**: Add reset keywords to `filter_extractor.py`:

```python
RESET_KEYWORDS = ["remove", "clear", "reset", "show all", "all products"]
if any(keyword in query.lower() for keyword in RESET_KEYWORDS):
    return [], latency
```

---

### GPU Not Detected

```bash
# Uninstall CPU torch
pip uninstall torch torchvision torchaudio -y

# Install GPU version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

---

## API Documentation

### Models

```python
class SearchRequest(BaseModel):
    query: str
    conversation_id: str
    top_k: int = 10

class SearchResult(BaseModel):
    id: str
    content: str
    score: float
    metadata: Dict[str, Any]

class FilterState(BaseModel):
    conditions: Dict[str, FilterCondition]
```

### Filter Operations

- `eq`: equals  
- `gt`: greater than  
- `lt`: less than  
- `gte`: greater than or equal  
- `lte`: less than or equal  
- `in`: in list  

---

## Known Limitations

- Small models (1–3B) may hallucinate filter values — use validation  
- First request after startup is slow (~5s) due to model loading  
- GPU required for <300ms latency targets  
- Conversation memory persists until database is cleared  

**Built with**: FastAPI, Qdrant, Ollama, SentenceTransformers, PEFT
```
