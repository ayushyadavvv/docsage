"""Saves chunks and searches them: vector search + keyword search + reranking."""

import threading
import uuid
from dataclasses import asdict, dataclass

from qdrant_client import QdrantClient
from qdrant_client import models as q

from . import config
from .bm25 import BM25
from .chunker import Chunk
from .models import Models

COLLECTION = "chunks"
MODES = ("keyword", "vector", "hybrid", "hybrid+rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Store:
    """Qdrant runs inside this process and saves to a folder, so there is no server to install."""

    def __init__(self, models: Models, path: str | None = None):
        self.models = models
        self.lock = threading.RLock()  # the embedded Qdrant is not made for parallel calls
        self.db = QdrantClient(path=path) if path else QdrantClient(":memory:")
        if not self.db.collection_exists(COLLECTION):
            self.db.create_collection(
                COLLECTION, vectors_config=q.VectorParams(size=models.size, distance=q.Distance.COSINE))
        self._refresh()

    def _refresh(self) -> None:
        """Rebuild the keyword index from what is saved."""
        points, offset = [], None
        while True:
            batch, offset = self.db.scroll(COLLECTION, limit=1000, offset=offset)
            points += batch
            if offset is None:
                break
        self.ids = [p.id for p in points]
        self.chunks = {p.id: Chunk(**p.payload) for p in points}
        self.bm25 = BM25([self.chunks[i].searchable for i in self.ids])

    def add(self, document: str, chunks: list[Chunk]) -> None:
        """Save a document. A document with the same name is replaced."""
        vectors = self.models.embed([c.searchable for c in chunks])  # slow, so done outside the lock
        with self.lock:
            self._delete(document)
            self.db.upsert(COLLECTION, [
                q.PointStruct(id=str(uuid.uuid4()), vector=v, payload=asdict(c))
                for c, v in zip(chunks, vectors, strict=True)
            ])
            self._refresh()

    def delete(self, document: str) -> bool:
        with self.lock:
            known = document in self.documents()
            self._delete(document)
            self._refresh()
            return known

    def _delete(self, document: str) -> None:
        self.db.delete(COLLECTION, q.FilterSelector(filter=q.Filter(
            must=[q.FieldCondition(key="document", match=q.MatchValue(value=document))])))

    def documents(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk in list(self.chunks.values()):
            counts[chunk.document] = counts.get(chunk.document, 0) + 1
        return dict(sorted(counts.items()))

    def search(self, question: str, limit: int = config.CONTEXT_CHUNKS, mode: str = "hybrid+rerank") -> list[Hit]:
        with self.lock:
            if not self.ids:
                return []
            keyword, vector = [], []
            if mode != "vector":
                keyword = [self.ids[i] for i in self.bm25.search(question, config.CANDIDATES)]
            if mode != "keyword":
                found = self.db.query_points(
                    COLLECTION, query=self.models.embed_question(question), limit=config.CANDIDATES)
                vector = [p.id for p in found.points]
            chunks = self.chunks
        ranked = fuse([keyword, vector])
        if mode != "hybrid+rerank":
            return [Hit(chunks[i], score) for i, score in ranked[:limit]]
        candidates = [chunks[i] for i, _ in ranked[: config.CANDIDATES]]
        scores = self.models.rerank(question, [c.searchable for c in candidates])
        hits = [Hit(c, s) for c, s in zip(candidates, scores, strict=True)]
        return sorted(hits, key=lambda h: -h.score)[:limit]


def fuse(rankings: list[list], k: int = 60) -> list[tuple]:
    """Reciprocal Rank Fusion: merge lists by position, not by score.

    A BM25 score of 12 and a cosine similarity of 0.8 can't be compared, but "first in both
    lists" can. Being high in either list helps; being high in both helps most.
    """
    scores: dict = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (k + position)
    return sorted(scores.items(), key=lambda s: -s[1])
