"""Armazenamento em memória: útil para demonstração rápida e para testes. Não persiste nada."""

import math
from threading import Lock
from uuid import UUID

from app.domain import Chunk, Document, SearchResult


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._documents: dict[UUID, Document] = {}
        self._entries: list[tuple[Chunk, list[float]]] = []
        self._lock = Lock()

    def add(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("cada trecho precisa de exatamente um embedding")
        with self._lock:
            self._documents[document.id] = document
            self._entries.extend(zip(chunks, embeddings, strict=True))

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        with self._lock:
            scored = [
                SearchResult(
                    chunk=chunk,
                    filename=self._documents[chunk.document_id].filename,
                    score=_cosine(query_embedding, embedding),
                )
                for chunk, embedding in self._entries
            ]
        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:top_k]

    def list_documents(self) -> list[Document]:
        with self._lock:
            return sorted(self._documents.values(), key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id: UUID) -> bool:
        with self._lock:
            if self._documents.pop(document_id, None) is None:
                return False
            self._entries = [e for e in self._entries if e[0].document_id != document_id]
            return True


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
