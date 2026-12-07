from typing import Protocol
from uuid import UUID

from app.domain import Chunk, Document, SearchResult


class VectorStore(Protocol):
    def add(
        self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None: ...

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]: ...

    def list_documents(self) -> list[Document]: ...

    def delete_document(self, document_id: UUID) -> bool: ...
