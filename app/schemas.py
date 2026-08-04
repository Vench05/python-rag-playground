from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str


class IndexResponse(BaseModel):
    collection: str
    chunks_created: int
    vectors_indexed: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)


class RetrievedContext(BaseModel):
    source: str
    chunk_index: int
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    contexts: list[RetrievedContext]
