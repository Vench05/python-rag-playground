from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models


class VectorStore:
    def __init__(self, path: str, collection_name: str):
        self.client = QdrantClient(path=path)
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name in existing:
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )

    def upsert(self, vectors: list[list[float]], payloads: list[dict[str, Any]]) -> int:
        points = [
            models.PointStruct(id=idx, vector=vector, payload=payload)
            for idx, (vector, payload) in enumerate(zip(vectors, payloads))
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def count(self) -> int:
        info = self.client.count(collection_name=self.collection_name, exact=True)
        return int(info.count)

    def search(self, query_vector: list[float], limit: int) -> list[tuple[float, dict[str, Any]]]:
        try:
            points = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                with_payload=True,
            ).points
        except AttributeError:
            points = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                with_payload=True,
            )

        results: list[tuple[float, dict[str, Any]]] = []
        for point in points:
            payload = dict(point.payload or {})
            score = float(getattr(point, "score", 0.0))
            results.append((score, payload))

        return results
