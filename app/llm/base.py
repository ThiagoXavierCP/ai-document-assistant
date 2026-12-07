from dataclasses import dataclass
from typing import Protocol

from app.domain import Citation, SearchResult


class LLMError(RuntimeError):
    """Falha ao gerar a resposta (indisponibilidade, limite de uso, recusa etc.)."""


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: list[Citation]


class AnswerGenerator(Protocol):
    def generate(self, question: str, sources: list[SearchResult]) -> GeneratedAnswer: ...
