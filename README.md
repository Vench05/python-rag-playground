# Simple RAG Playground

Minimal Retrieval-Augmented Generation API using:
- FastAPI
- OpenAI embeddings + chat
- Qdrant local mode (embedded, disk-backed)

## 1) Setup

Install dependencies (using your preferred toolchain for pyproject-based projects).

Required environment variables:

```bash
export OPENAI_API_KEY="your_openai_api_key"
```

Optional environment variables:

```bash
export OPENAI_EMBEDDING_MODEL="text-embedding-3-small"
export OPENAI_CHAT_MODEL="gpt-4o-mini"
export QDRANT_PATH=".qdrant"
export QDRANT_COLLECTION="simple_rag"
export RAG_SOURCE_FILE="data/source.md"
export RAG_CHUNK_SIZE="800"
export RAG_CHUNK_OVERLAP="120"
export RAG_TOP_K="4"
export RAG_MIN_SCORE="0.25"
```

## 2) Run API

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

## 3) Endpoints

Health check:

```bash
curl -s http://127.0.0.1:8000/health
```

Index/bootstrap local file into Qdrant:

```bash
curl -s -X POST http://127.0.0.1:8000/index
```

Query:

```bash
curl -s -X POST http://127.0.0.1:8000/query \
	-H "Content-Type: application/json" \
	-d '{"question":"What is FastAPI?"}'
```

Unknown query behavior example:

```bash
curl -s -X POST http://127.0.0.1:8000/query \
	-H "Content-Type: application/json" \
	-d '{"question":"Who won the 2040 world cup?"}'
```

Expected behavior for weak/empty retrieval:
- Answer should be: `I do not know based on the provided context.`

## 4) Project layout

- `main.py`: FastAPI app and endpoints (`/health`, `/index`, `/query`).
- `app/config.py`: Environment-based settings and validation.
- `app/ingest.py`: Source loader and deterministic chunking.
- `app/openai_client.py`: Embedding and grounded answer generation.
- `app/vector_store.py`: Qdrant local-mode collection and search operations.
- `app/rag_service.py`: Pipeline orchestration for indexing and querying.
- `data/source.md`: Single local knowledge source file.

## 5) Troubleshooting

- Missing API key:
	- Symptom: `OPENAI_API_KEY is required.`
	- Fix: set `OPENAI_API_KEY` in your shell or `.env`.

- Missing source file:
	- Symptom: `Source file not found: ...`
	- Fix: set `RAG_SOURCE_FILE` to an existing `.txt` or `.md` path.

- Empty retrieval results:
	- Symptom: answer returns fallback abstain text.
	- Fix: run `/index` first, confirm your source has relevant content, and tune `RAG_MIN_SCORE`.
