# 🚀 Quick Start Guide

## Installation & Setup (5 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set OpenAI API Key
```bash
export OPENAI_API_KEY='sk-your-key-here'
```

### 3. Run Application
```bash
streamlit run app.py
```

### 4. Access UI
Open browser: http://localhost:8501

---

## How It Works (30 seconds)

```
User Query → RAG Tool (product search) → LLM (with context) → Canvas (UI) → Response
```

**Example:**
- Input: "I need shampoo for dry hair"
- RAG finds: 15 relevant products
- LLM generates: Short recommendation (text + audio)
- Canvas shows: Product cards with images
- Total time: ~2 seconds

---

## File Structure

```
app.py                    # Run this! (streamlit run app.py)
rag_pipeline/
  ├── pipeline.py         # Main logic (handle_simple_parallel)
  ├── llm.py             # OpenAI calls
  ├── tools.py           # Product search
  ├── canvas_agent.py    # UI generation
  └── config.py          # Settings
product.json             # Product catalog (15 items)
```

---

## Configuration

### Change Model
Edit `rag_pipeline/config.py`:
```python
MODEL_MAIN = "gpt-4o"  # For text-only (faster, cheaper)
# or
MODEL_MAIN = "gpt-4o-audio-preview"  # For audio (current)
```

### Adjust Response Length
Edit `rag_pipeline/pipeline.py` (line ~3370):
```python
max_tokens=200  # Increase for longer responses
```

### Change Number of Products
Edit `rag_pipeline/config.py`:
```python
TOPK_RETRIEVE = 20  # More products (currently 15)
```

---

## Testing

```bash
# Test basic flow
python -c "
from rag_pipeline import EnhancedPipeline
from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory
from enhanced_knowledge_base import create_comprehensive_knowledge_base

# Initialize
index = EnhancedVectorIndex('text-embedding-3-small')
index.add_product_docs(create_comprehensive_knowledge_base())
index.build()
pipeline = EnhancedPipeline(index, SemanticCache(), Memory())

# Test query
result = pipeline.handle('I need shampoo')
print(result['answer'])
"
```

---

## Troubleshooting

### No Audio?
Check `pipeline.py` line ~3365:
```python
modalities=["text", "audio"],  # Must include both
```

### Canvas is None?
Check `canvas_agent.py` line ~214:
```python
model="gpt-4o",  # NOT "gpt-4o-audio-preview"
```

### API Key Error?
```bash
echo $OPENAI_API_KEY  # Should print sk-...
```

---

## Common Tasks

### Add New Products
1. Edit `product.json`
2. Restart app (index rebuilds automatically)

### Change Voice
Edit `pipeline.py` line ~3367:
```python
audio={"voice": "nova", "format": "pcm16"},  # Options: alloy, echo, fable, onyx, nova, shimmer
```

### Disable Canvas
Edit `pipeline.py` line ~3420:
```python
# canvas_spec = generate_canvas_spec(...)  # Comment out
canvas_spec = None
```

---