"""Armazenamento persistente no PostgreSQL com a extensão pgvector."""

from importlib.resources import files
from uuid import UUID

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.domain import Chunk, Document, SearchResult


class PgVectorStore:
    def __init__(self, database_url: str, dimension: int) -> None:
        self._create_schema(database_url, dimension)
        self._pool = ConnectionPool(
            database_url, min_size=1, max_size=5, configure=register_vector, open=True
        )

    @staticmethod
    def _create_schema(database_url: str, dimension: int) -> None:
        # A extensão precisa existir antes de register_vector, então usamos uma conexão avulsa.
        sql = files("app.store").joinpath("schema.sql").read_text(encoding="utf-8")
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(sql.replace("{dimension}", str(int(dimension))))

    def close(self) -> None:
        self._pool.close()

    def add(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("cada trecho precisa de exatamente um embedding")
        # Documento e trechos na mesma transação: ou entra tudo, ou nada.
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO documents (id, filename, content_type, chunk_count, created_at)"
                " VALUES (%s, %s, %s, %s, %s)",
                (
                    document.id,
                    document.filename,
                    document.content_type,
                    document.chunk_count,
                    document.created_at,
                ),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, chunk_index, content, page, embedding)"
                    " VALUES (%s, %s, %s, %s, %s)",
                    [
                        (c.document_id, c.index, c.text, c.page, Vector(e))
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        # <=> é a distância de cosseno do pgvector; similaridade = 1 - distância.
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.document_id, c.chunk_index, c.content, c.page, d.filename,
                       1 - (c.embedding <=> %(q)s) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.embedding <=> %(q)s
                LIMIT %(k)s
                """,
                {"q": Vector(query_embedding), "k": top_k},
            ).fetchall()
        return [
            SearchResult(
                chunk=Chunk(document_id=doc_id, index=index, text=content, page=page),
                filename=filename,
                score=float(score),
            )
            for doc_id, index, content, page, filename, score in rows
        ]

    def list_documents(self) -> list[Document]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, filename, content_type, chunk_count, created_at"
                " FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [
            Document(id=id_, filename=fn, content_type=ct, chunk_count=cc, created_at=at)
            for id_, fn, ct, cc, at in rows
        ]

    def delete_document(self, document_id: UUID) -> bool:
        with self._pool.connection() as conn:
            result = conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            return result.rowcount > 0
