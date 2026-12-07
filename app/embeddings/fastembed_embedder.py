"""Embeddings locais com fastembed (ONNX Runtime): rodam em CPU, sem chave de API e sem custo."""


class FastEmbedEmbedder:
    def __init__(self, model_name: str, dimension: int) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "fastembed não está instalado. Rode: pip install '.[embeddings]'"
            ) from exc

        self._model = TextEmbedding(model_name=model_name)
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
