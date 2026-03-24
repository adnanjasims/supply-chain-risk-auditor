# Multi-Agent Supply Chain Risk Auditor

This project runs a LangGraph workflow that combines open-web search, local PDF retrieval with ChromaDB, and LLM agents to produce a structured supplier risk memo across **financial**, **geopolitical**, and **compliance** categories.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# edit .env (default mode uses local ollama)
```

Put PDF whitepapers in `reports/`. On the first run, the app builds `.chroma_db/`. If you add new PDFs later, delete `.chroma_db/` and run again so the index rebuilds.

For free local mode, install ollama, start the server, and pull the models:

```bash
brew install ollama
ollama serve
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

## Run

```bash
python main.py --supplier "Company Name"
python main.py --supplier "Company Name" --out audit_report.md
```

## Flow

1. **Search** - Tavily if `TAVILY_API_KEY` is set, otherwise DuckDuckGo.
2. **RAG** - top-k chunks from `reports/*.pdf` (ollama embeddings by default).
3. **Analyst** - structured extraction into the three risk categories.
4. **Reporter** - final markdown audit memo.

## Env vars

| Variable | Required | Role |
|----------|----------|------|
| `LLM_PROVIDER` | No | `ollama` (default) or `openai` |
| `EMBEDDING_PROVIDER` | No | `ollama` (default) or `openai` |
| `OLLAMA_BASE_URL` | No | Default `http://localhost:11434` |
| `OLLAMA_MODEL` | No | Default `llama3.1:8b` |
| `OLLAMA_EMBED_MODEL` | No | Default `nomic-embed-text` |
| `TAVILY_API_KEY` | No | Preferred web search |
| `OPENAI_API_KEY` | only if openai provider | llm + embeddings |
| `OPENAI_MODEL` | No | Default `gpt-4o-mini` |
