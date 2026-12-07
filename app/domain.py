"""Objetos de domínio compartilhados entre as camadas."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid4


@dataclass(frozen=True)
class Document:
    filename: str
    content_type: str
    chunk_count: int
    id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class Chunk:
    """Um trecho do documento, a unidade que é indexada e recuperada."""

    document_id: UUID
    index: int
    text: str
    page: int | None = None


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    filename: str
    score: float  # similaridade de cosseno: 1.0 = idêntico


@dataclass(frozen=True)
class Citation:
    source_number: int  # posição do trecho na lista enviada ao modelo (1, 2, 3...)
    filename: str
    page: int | None
    quote: str


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    sources: list[SearchResult]
    answered_from_documents: bool
