For docker route, use below and only do ollama runs
```bash
docker compose up -d --build
```
otherwise make venv n install requirements.txt
then run
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8003 --reload
```

to run this project you need atleast >50gb vram

run below models in seperate terminals
```bash
ollama run gpt-oss:20b --keepalive=-1m
```

```bash
ollama run qwen3:30b-a3b-instruct-2507-q4_K_M --keepalive=-1m
```

```bash 
ollama run qwen3-beauty:latest --keepalive=-1m
```

the qwen3 beauty model is a custom finetuned model from qwen3 4b for extracting data in correct format from user query as required, only in case hybrid rag

for hybrid RAG you will also need qdrant server

```bash
docker run -d -p 6333:6333 qdrant/qdrant
```
NOTE: No need seperate qdrant terminal instance if you go docker compose, as docker compose already has a qdrant instance

then you can run api