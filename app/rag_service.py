from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.ingest import chunk_text, load_source_text
from app.openai_client import OpenAIService
from app.schemas import RetrievedContext
from app.vector_store import VectorStore


@dataclass
class IndexResult:
    collection: str
    chunks_created: int
    vectors_indexed: int


class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.openai = OpenAIService(
            api_key=settings.openai_api_key,
            embedding_model=settings.embedding_model,
            chat_model=settings.chat_model,
        )
        self.vectors = VectorStore(
            path=settings.qdrant_path,
            collection_name=settings.qdrant_collection,
        )

    def index_source_document(self) -> IndexResult:
        source = load_source_text(self.settings.source_file)
        chunks = chunk_text(source, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise ValueError("Source file is empty after preprocessing.")

        embeddings = self.openai.embed_texts(chunks)
        self.vectors.ensure_collection(vector_size=len(embeddings[0]))

        payloads = [
            {
                "source": self.settings.source_file,
                "chunk_index": idx,
                "text": chunk,
            }
            for idx, chunk in enumerate(chunks)
        ]
        indexed = self.vectors.upsert(embeddings, payloads)

        return IndexResult(
            collection=self.settings.qdrant_collection,
            chunks_created=len(chunks),
            vectors_indexed=indexed,
        )

    def ask(self, question: str) -> tuple[str, list[RetrievedContext]]:
        query_vector = self.openai.embed_texts([question])[0]
        raw_results = self.vectors.search(query_vector, self.settings.top_k)

        contexts: list[RetrievedContext] = []
        context_strings: list[str] = []
        for score, payload in raw_results:
            if score < self.settings.min_score:
                continue

            text = str(payload.get("text", ""))
            source = str(payload.get("source", self.settings.source_file))
            chunk_index = int(payload.get("chunk_index", -1))
            contexts.append(
                RetrievedContext(
                    source=source,
                    chunk_index=chunk_index,
                    score=score,
                    text=text,
                )
            )
            context_strings.append(f"[{source}#{chunk_index}] {text}")

        if not contexts:
            return "I do not know based on the provided context.", []

        answer = self.openai.generate_answer(question, context_strings)
        return answer, contexts
