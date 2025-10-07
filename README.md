## Quick Start

1. Create a virtual environment (optional) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Make sure the Ollama daemon is running locally (for embeddings and lightweight generations).
3. Set your OpenAI API key if you want to use the hosted model:
   ```bash
   export OPENAI_API_KEY="sk-..."
   ```
4. Launch the assistant:
   ```bash
   python3 rag_openai_main.py
   ```

The app automatically loads `product.json` into the vector index and falls back to `enhanced_knowledge_base.py` if the file is missing. Use the interactive prompts to test retrieval and generation.
