# 👋 Welcome to the RAG Chatbot Handover

**Last Updated:** November 15, 2025  
**Status:** ✅ Production Ready

---

## 🎯 Quick Summary

This is a voice-enabled RAG (Retrieval Augmented Generation) chatbot for beauty product recommendations. It's optimized for **sub-2-second** response time with audio output and visual canvas display.

### Current State:
- ✅ Fully functional and tested
- ✅ Latency optimized (~2 seconds)
- ✅ Code cleaned up and documented
- ✅ Ready for handover

---

## 📚 Documentation Files

Start here based on what you need:

### 🚀 **Getting Started** (Read First!)
**File:** `QUICK_START.md`  
**Time:** 5 minutes  
**Purpose:** Get the app running quickly

**What's inside:**
- Installation steps (3 commands)
- Basic configuration
- How to run the app
- Quick troubleshooting

---

### 📖 **Complete Documentation** (Read Second)
**File:** `HANDOVER_DOCUMENTATION.md`  
**Time:** 30-60 minutes  
**Purpose:** Understand the entire system

**What's inside:**
- System architecture & data flow
- All components explained
- API reference
- Configuration guide
- Deployment instructions
- Troubleshooting guide
- Performance metrics
- Future enhancement suggestions

---
---

## 🏃 Quick Start (30 Seconds)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set API key
export OPENAI_API_KEY='sk-...'

# 3. Run
streamlit run app.py

# 4. Open browser
# http://localhost:8501
```

---

## 🎨 System Architecture (High Level)

```
User Query
    ↓
RAG Tool (semantic product search)
    ↓
LLM (GPT-4o-audio-preview)
    ├─→ Text Response
    ├─→ Audio Response (PCM16 → WAV)
    └─→ Canvas Spec (GPT-4o)
    ↓
Display (Streamlit UI)
```

**Latency:** ~2.2 seconds end-to-end

---

## ⚙️ Key Configuration

**Models:**
- Main LLM: `gpt-4o-audio-preview` (for audio)
- Canvas: `gpt-4o` (text-only, faster)
- Embeddings: `text-embedding-3-small`

**Performance Settings:**
- `max_tokens`: 200 (balance speed vs completeness)
- `TOPK_RETRIEVE`: 15 (products returned)
- `temperature`: 0.3 (consistent responses)

**Change these in:** `rag_pipeline/config.py`

---

## 🔍 Code Navigation

### Where is the main logic?
```python
rag_pipeline/pipeline.py
  └─→ EnhancedPipeline.handle()
      └─→ handle_simple_parallel()  # ← This is where everything happens!
```

### What does `handle_simple_parallel()` do?
1. Checks if query is chitchat (skip RAG if yes)
2. Executes RAG tool directly (semantic search)
3. Builds minimal prompt with top 3 products
4. Makes **single** LLM call with streaming
5. Generates canvas (product UI)
6. Returns response (text + audio + canvas)

---

## 🐛 Troubleshooting

### Problem: "OpenAI API key not found"
```bash
export OPENAI_API_KEY='sk-...'
```

### Problem: "Canvas is None"
- Check: `canvas_agent.py` uses `model="gpt-4o"`
- NOT `"gpt-4o-audio-preview"`

### Problem: "No audio output"
- Check: `pipeline.py` has `modalities=["text", "audio"]`
- Check: `audio={"voice": "alloy", "format": "pcm16"}`

### Problem: "Responses are truncated"
- Increase `max_tokens` in `pipeline.py` (line ~3380)
- Currently: 200 → Try: 300
---
