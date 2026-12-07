"""Dublês de teste: substituem o modelo de embeddings e o Claude, sem rede e sem custo."""

import hashlib
import math
import re

from app.domain import Citation, SearchResult
from app.llm.base import GeneratedAnswer, LLMError


class FakeEmbedder:
    """Embedding por "saco de palavras" com hashing.

    Textos que compartilham palavras ficam próximos, o que basta para testar a busca
    de forma determinística, sem baixar um modelo de verdade.
    """

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"\w{3,}", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class FakeGenerator:
    """Responde citando o primeiro trecho recebido e registra as chamadas."""

    def __init__(self, error: LLMError | None = None) -> None:
        self.calls: list[tuple[str, list[SearchResult]]] = []
        self._error = error

    def generate(self, question: str, sources: list[SearchResult]) -> GeneratedAnswer:
        self.calls.append((question, sources))
        if self._error:
            raise self._error
        top = sources[0]
        return GeneratedAnswer(
            text=f"Segundo o documento: {top.chunk.text[:40]}[1]",
            citations=[
                Citation(
                    source_number=1,
                    filename=top.filename,
                    page=top.chunk.page,
                    quote=top.chunk.text[:40],
                )
            ],
        )


def make_pdf(pages: list[str]) -> bytes:
    """Gera um PDF mínimo e válido com uma linha de texto por página."""
    objects: list[bytes] = []
    page_ids = [3 + 2 * i for i in range(len(pages))]
    font_id = 3 + 2 * len(pages)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    for i, text in enumerate(pages):
        content_id = page_ids[i] + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)
