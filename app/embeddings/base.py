from typing import Protocol


class Embedder(Protocol):
    """Transforma textos em vetores. Textos com significado parecido geram vetores próximos."""

    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...
