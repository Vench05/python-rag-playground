from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    embedding_model: str
    chat_model: str
    qdrant_path: str
    qdrant_collection: str
    source_file: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_score: float


def _read_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw)


def _read_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    return float(raw)


def get_settings() -> Settings:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY is required.")

    chunk_size = _read_int("RAG_CHUNK_SIZE", 800)
    chunk_overlap = _read_int("RAG_CHUNK_OVERLAP", 120)
    if chunk_size <= 0:
        raise ValueError("RAG_CHUNK_SIZE must be > 0")
    if chunk_overlap < 0:
        raise ValueError("RAG_CHUNK_OVERLAP must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")

    return Settings(
        openai_api_key=key,
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        qdrant_path=os.getenv("QDRANT_PATH", ".qdrant"),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "simple_rag"),
        source_file=os.getenv("RAG_SOURCE_FILE", "data/source.md"),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=_read_int("RAG_TOP_K", 4),
        min_score=_read_float("RAG_MIN_SCORE", 0.25),
    )
