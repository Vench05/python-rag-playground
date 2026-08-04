from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.rag_service import RAGService
from app.schemas import HealthResponse, IndexResponse, QueryRequest, QueryResponse

app = FastAPI(title="Simple RAG API", version="0.1.0")


def _build_service() -> RAGService:
    settings = get_settings()
    return RAGService(settings)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/index", response_model=IndexResponse)
def index() -> IndexResponse:
    try:
        service = _build_service()
        result = service.index_source_document()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    return IndexResponse(
        collection=result.collection,
        chunks_created=result.chunks_created,
        vectors_indexed=result.vectors_indexed,
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    try:
        service = _build_service()
        answer, contexts = service.ask(request.question)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

    return QueryResponse(answer=answer, contexts=contexts)
