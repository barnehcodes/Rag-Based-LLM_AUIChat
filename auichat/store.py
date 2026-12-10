"""Qdrant collection with dense (BGE) + sparse (BM25) vectors, queried with hybrid search."""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from auichat.config import Settings
from auichat.ingest import Chunk

DENSE = "dense"
SPARSE = "bm25"


@dataclass
class Hit:
    text: str
    source: str
    page: int
    score: float


class VectorStore:
    def __init__(self, settings: Settings, client: QdrantClient | None = None):
        self.settings = settings
        self.collection = settings.qdrant_collection
        self.client = client or QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30
        )

    def recreate_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self.client.get_embedding_size(self.settings.dense_model),
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.create_payload_index(self.collection, "source", models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: Iterable[Chunk], batch_size: int = 64) -> int:
        batch: list[models.PointStruct] = []
        total = 0
        for chunk in chunks:
            batch.append(self._to_point(chunk))
            if len(batch) == batch_size:
                self.client.upsert(self.collection, batch)
                total += len(batch)
                batch = []
        if batch:
            self.client.upsert(self.collection, batch)
            total += len(batch)
        return total

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def search(
        self, query: str, limit: int | None = None, mode: str = "hybrid", sparse_weight: float | None = None
    ) -> list[Hit]:
        """`mode` is "hybrid" (dense + BM25 fused with weighted RRF), "dense" or "sparse"."""
        limit = limit or self.settings.top_k
        if sparse_weight is None:
            sparse_weight = self.settings.sparse_weight
        dense = models.Document(text=query, model=self.settings.dense_model)
        sparse = models.Document(text=query, model=self.settings.sparse_model)

        if mode == "hybrid":
            result = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=dense, using=DENSE, limit=limit * 4),
                    models.Prefetch(query=sparse, using=SPARSE, limit=limit * 4),
                ],
                query=models.RrfQuery(rrf=models.Rrf(weights=[1.0, sparse_weight])),
                limit=limit,
                with_payload=True,
            )
        elif mode in ("dense", "sparse"):
            result = self.client.query_points(
                self.collection,
                query=dense if mode == "dense" else sparse,
                using=DENSE if mode == "dense" else SPARSE,
                limit=limit,
                with_payload=True,
            )
        else:
            raise ValueError(f"Unknown search mode: {mode}")

        return [
            Hit(
                text=p.payload["text"],
                source=p.payload["source"],
                page=p.payload["page"],
                score=p.score,
            )
            for p in result.points
        ]

    def _to_point(self, chunk: Chunk) -> models.PointStruct:
        # Deterministic IDs make re-ingestion idempotent.
        point_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.source}:{chunk.page}:{chunk.text}")
        return models.PointStruct(
            id=str(point_id),
            vector={
                DENSE: models.Document(text=chunk.text, model=self.settings.dense_model),
                SPARSE: models.Document(text=chunk.text, model=self.settings.sparse_model),
            },
            payload=chunk.to_dict(),
        )
