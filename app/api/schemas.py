from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.domain import Answer, Document


class DocumentOut(BaseModel):
    id: UUID
    filename: str
    content_type: str
    chunk_count: int
    created_at: datetime

    @classmethod
    def from_domain(cls, document: Document) -> "DocumentOut":
        return cls(
            id=document.id,
            filename=document.filename,
            content_type=document.content_type,
            chunk_count=document.chunk_count,
            created_at=document.created_at,
        )


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["Qual o prazo de entrega?"])
    top_k: int | None = Field(default=None, ge=1, le=20)


class CitationOut(BaseModel):
    source: int = Field(description="Número da fonte, igual ao marcador [n] na resposta")
    filename: str
    page: int | None
    quote: str


class SourceOut(BaseModel):
    number: int
    filename: str
    page: int | None
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    answered_from_documents: bool
    citations: list[CitationOut]
    sources: list[SourceOut]

    @classmethod
    def from_domain(cls, answer: Answer) -> "AskResponse":
        return cls(
            answer=answer.text,
            answered_from_documents=answer.answered_from_documents,
            citations=[
                CitationOut(source=c.source_number, filename=c.filename, page=c.page, quote=c.quote)
                for c in answer.citations
            ],
            sources=[
                SourceOut(
                    number=number,
                    filename=s.filename,
                    page=s.chunk.page,
                    score=round(s.score, 4),
                    excerpt=s.chunk.text[:300],
                )
                for number, s in enumerate(answer.sources, start=1)
            ],
        )


class ErrorOut(BaseModel):
    detail: str
