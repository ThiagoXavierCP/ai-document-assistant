"""Divide texto em trechos de tamanho limitado, respeitando parágrafos e frases.

Trechos pequenos e coesos melhoram a busca: o embedding de um trecho que fala de
um único assunto fica mais próximo da pergunta sobre aquele assunto. A sobreposição
entre trechos evita que uma informação seja cortada ao meio na fronteira.
"""

import re

_SEPARATORS = ["\n\n", "\n", ". ", " "]


def split_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap precisa ser menor que chunk_size")

    text = _normalize(text)
    if not text:
        return []

    pieces = _split_recursive(text, chunk_size, _SEPARATORS)
    return _merge(pieces, chunk_size, overlap)


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_recursive(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Quebra no maior separador possível até todas as partes caberem em chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator, *rest = separators
    parts = text.split(separator)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, rest)

    pieces: list[str] = []
    for i, part in enumerate(parts):
        # Mantém o separador no fim da parte para não perder pontuação e quebras.
        piece = part + separator if i < len(parts) - 1 else part
        if piece.strip():
            pieces.extend(_split_recursive(piece, chunk_size, rest))
    return pieces


def _merge(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Junta partes pequenas em trechos de até chunk_size, com sobreposição entre eles."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            current = _tail(current, overlap)
            # Se a sobreposição + a próxima parte não couberem, começa limpo.
            if len(current) + len(piece) > chunk_size:
                current = ""
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _tail(text: str, size: int) -> str:
    """Últimos `size` caracteres, começando numa palavra inteira."""
    if size <= 0 or len(text) <= size:
        return text if size > 0 else ""
    tail = text[-size:]
    first_space = tail.find(" ")
    return tail[first_space + 1 :] if first_space != -1 else tail
