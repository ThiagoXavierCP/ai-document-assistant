"""Extrai texto de arquivos enviados, preservando o número da página quando existe."""

import io
from dataclasses import dataclass
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class UnsupportedFileError(ValueError):
    pass


class EmptyDocumentError(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    text: str
    number: int | None  # None para formatos sem paginação (txt, md)


def load_pages(filename: str, data: bytes) -> list[Page]:
    extension = PurePath(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileError(
            f"Formato '{extension or filename}' não suportado. Use: {allowed}"
        )

    pages = _load_pdf(data) if extension == ".pdf" else [Page(_decode_text(data), None)]
    pages = [page for page in pages if page.text.strip()]
    if not pages:
        raise EmptyDocumentError(
            "Não foi possível extrair texto do arquivo. "
            "PDFs escaneados (imagem) não são suportados."
        )
    return pages


def _load_pdf(data: bytes) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(data))
        return [
            Page(page.extract_text() or "", number)
            for number, page in enumerate(reader.pages, start=1)
        ]
    except PdfReadError as exc:
        raise UnsupportedFileError(f"PDF inválido ou corrompido: {exc}") from exc


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")
