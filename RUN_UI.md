# Running the Web UI

## Quick Start

1. **Install Streamlit** (if not already installed):
   ```bash
   pip install streamlit
   ```

2. **Set your OpenAI API key**:
   ```bash
   export OPENAI_API_KEY="sk-..."
   ```

3. **Launch the web application**:
   ```bash
   streamlit run app.py
   ```

4. **Open your browser** to the URL shown (typically http://localhost:8501)

## Features

### 💬 Chat Interface
- **Real-time streaming**: See the AI's response as it's being generated
- **Message history**: All conversations are preserved within the session
- **Rich formatting**: Messages are beautifully styled with proper formatting

### 📊 Performance Metrics
Each response shows:
- **Category & Intent**: What the AI understood about your query
- **Tools Used**: Which tools were called (if any)
- **Context Reuse**: Whether cached context was reused (shows similarity score)
- **Timing Breakdown**: Detailed performance metrics for each step
- **E2E Latency**: Total time to first token

### 🔧 Session Management
- **Persistent session**: Your conversation persists as long as the browser tab is open
- **Clear conversation**: Reset the chat and start fresh
- **Export conversation**: Download your conversation history as JSON
- **Session statistics**: View total turns, cached contexts, and more

### 📈 Sidebar Information
- **System info**: Current models and knowledge base details
- **Session stats**: Number of messages, turns, and cached contexts
- **Quick actions**: Clear or export your conversation

## UI Components

### Main Chat Area
- User messages appear with a blue accent
- Assistant messages appear with a green accent
- Streaming responses update in real-time

### Metrics Display
Each assistant response shows:
```
📂 Category  🎯 Intent  💾 Cached  🔧 Tool Name  ♻️ Reused (sim: 0.87)

⏱️ Performance: 1234.5ms total
  [Show detailed timings]
    • Classification Ms: 550.0ms
    • Embed Ms: 420.0ms
    • Main Llm First Token Ms: 1200.0ms
    • E2e Ms: 1234.5ms
```

### Sidebar Panels

**System Information**
- Main LLM model
- Small LLM model
- Embedding model
- Number of documents in knowledge base

**Session Information**
- Unique session ID
- Message count
- Total conversation turns
- Number of cached contexts

**Actions**
- Clear conversation (reset session)
- Export conversation (download JSON)

## Example Usage Flow

1. **Start a conversation**:
   ```
   You: "Show me shampoos for dry hair"
   Bot: [Streams response with 5 shampoo recommendations]
   Metrics: 🔧 product_knowledge_base_retriever | ⏱️ 1500ms
   ```

2. **Ask follow-up question**:
   ```
   You: "which is cheapest?"
   Bot: [Streams response comparing prices from cached context]
   Metrics: ♻️ Reused (sim: 0.87) | ⏱️ 800ms
   ```

3. **Switch topics**:
   ```
   You: "show me running shoes"
   Bot: [Streams response with shoe recommendations]
   Metrics: 🔧 product_knowledge_base_retriever | ⏱️ 1400ms
   ```

## Session Management Details

### How Sessions Work
- Each browser tab gets a unique session ID (timestamp-based)
- Session state includes:
  - Conversation history
  - Memory (category-specific turns)
  - Semantic cache (cached answers)
  - Recent tool contexts (for context reuse)

### Session Persistence
- ✅ Sessions persist across page refreshes (Streamlit handles this)
- ✅ Multiple tabs = multiple independent sessions
- ✅ Each session has its own memory and cache
- ❌ Closing the tab destroys the session

### Exporting Sessions
Click "📥 Export Conversation" to download a JSON file containing:
```json
{
  "session_id": 1234567890,
  "messages": [
    {
      "role": "user",
      "content": "Show me shampoos",
      ...
    },
    {
      "role": "assistant",
      "content": "Here are some shampoos...",
      "metadata": {
        "category": "haircare",
        "intent": "RAG",
        "tools_used": ["product_knowledge_base_retriever"],
        "timings_ms": {...}
      }
    }
  ],
  "conversation_history": [...]
}
```

## Keyboard Shortcuts

- **Enter**: Send message
- **Shift + Enter**: New line in input (if multi-line input is enabled)

## Troubleshooting

### Port Already in Use
If you see `Address already in use`:
```bash
streamlit run app.py --server.port 8502
```

### API Key Not Found
Make sure your OpenAI API key is set:
```bash
echo $OPENAI_API_KEY  # Should print your key
```

### Slow Initial Load
First load takes longer because:
1. Loading product data from `product.json`
2. Generating embeddings for all products
3. Building the vector index

Subsequent loads use cached embeddings from `cache/` directory.

### Streaming Not Visible
If streaming isn't smooth:
1. Check your internet connection (OpenAI API latency)
2. Try refreshing the page
3. Check browser console for errors

## Advanced Configuration

### Streamlit Settings
Edit `.streamlit/config.toml` to customize:
- Theme colors
- Server settings
- Upload limits

### RAG Pipeline Settings
Edit `rag_pipeline/config.py` to adjust:
- `CONTEXT_REUSE_SIM_THRESHOLD`: Similarity threshold for context reuse
- `CONTEXT_REUSE_RECENCY_SECONDS`: Max age for cached contexts
- Model selections

## Production Deployment

For production deployment:

1. **Use Streamlit Cloud** (easiest):
   ```bash
   # Push to GitHub
   git push origin main
   
   # Deploy on streamlit.io
   # Connect your GitHub repo
   # Set OPENAI_API_KEY in Secrets
   ```

2. **Self-hosted with Docker**:
   ```dockerfile
   FROM python:3.11-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   COPY . .
   EXPOSE 8501
   CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```

3. **Set environment variables**:
   - Create `.streamlit/secrets.toml`:
     ```toml
     OPENAI_API_KEY = "sk-..."
     ```

## Performance Tips

1. **Context reuse is working** when you see: ♻️ Reused (sim: X.XX)
2. **Fast responses** (< 1000ms) usually mean cache hit or context reuse
3. **Slow responses** (> 2000ms) mean new tool calls and LLM generation
4. **Monitor "Cached Contexts"** in sidebar to see active context reuse

