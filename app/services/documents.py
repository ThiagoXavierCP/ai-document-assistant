"""Casos de uso: indexar documentos e responder perguntas sobre eles."""

import logging
from uuid import UUID

from app.domain import Answer, Chunk, Document
from app.embeddings.base import Embedder
from app.ingestion.chunker import split_text
from app.ingestion.loaders import load_pages
from app.llm.base import AnswerGenerator
from app.store.base import VectorStore

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = (
    "Não encontrei essa informação nos documentos enviados. "
    "Tente reformular a pergunta ou envie um documento que trate do assunto."
)


class DocumentService:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        generator: AnswerGenerator,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        top_k: int = 5,
        min_score: float = 0.25,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._generator = generator
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._top_k = top_k
        self._min_score = min_score

    def ingest(self, filename: str, content_type: str, data: bytes) -> Document:
        pages = load_pages(filename, data)

        # O documento é criado antes para que os trechos já nasçam com o id dele.
        draft = Document(filename=filename, content_type=content_type, chunk_count=0)
        chunks: list[Chunk] = []
        for page in pages:
            for text in split_text(page.text, self._chunk_size, self._chunk_overlap):
                chunks.append(
                    Chunk(document_id=draft.id, index=len(chunks), text=text, page=page.number)
                )

        document = Document(
            id=draft.id,
            filename=filename,
            content_type=content_type,
            chunk_count=len(chunks),
            created_at=draft.created_at,
        )
        embeddings = self._embedder.embed_documents([chunk.text for chunk in chunks])
        self._store.add(document, chunks, embeddings)
        logger.info("Documento %s indexado com %d trechos", filename, len(chunks))
        return document

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        query_embedding = self._embedder.embed_query(question)
        results = self._store.search(query_embedding, top_k or self._top_k)
        relevant = [r for r in results if r.score >= self._min_score]

        # Sem trecho relevante, não vale a pena chamar o modelo: a resposta seria
        # "não sei" de qualquer jeito, e economizamos custo e latência.
        if not relevant:
            return Answer(
                text=NOT_FOUND_MESSAGE, citations=[], sources=[], answered_from_documents=False
            )

        generated = self._generator.generate(question, relevant)
        return Answer(
            text=generated.text,
            citations=generated.citations,
            sources=relevant,
            answered_from_documents=bool(generated.citations),
        )

    def list_documents(self) -> list[Document]:
        return self._store.list_documents()

    def delete_document(self, document_id: UUID) -> bool:
        return self._store.delete_document(document_id)
