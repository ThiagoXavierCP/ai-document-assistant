import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes import router
from app.config import Settings, get_settings
from app.services.documents import DocumentService

STATIC_DIR = Path(__file__).parent / "static"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def build_service(settings: Settings) -> tuple[DocumentService, object]:
    """Monta as dependências reais a partir da configuração."""
    import anthropic

    from app.embeddings.fastembed_embedder import FastEmbedEmbedder
    from app.llm.claude import ClaudeAnswerGenerator

    if settings.vector_store == "postgres":
        from app.store.pgvector_store import PgVectorStore

        store = PgVectorStore(settings.database_url, settings.embedding_dimension)
    else:
        from app.store.memory import InMemoryVectorStore

        store = InMemoryVectorStore()

    if settings.anthropic_api_key:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    else:
        # A aplicação sobe mesmo sem chave: dá para indexar documentos e ver a busca.
        # Só as perguntas respondem com um aviso pedindo a configuração.
        logging.getLogger(__name__).warning(
            "ANTHROPIC_API_KEY não definida: as perguntas não serão respondidas."
        )
        client = None

    service = DocumentService(
        store=store,
        embedder=FastEmbedEmbedder(settings.embedding_model, settings.embedding_dimension),
        generator=ClaudeAnswerGenerator(
            client,
            model=settings.claude_model,
            effort=settings.claude_effort,
            max_tokens=settings.max_answer_tokens,
        ),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
        min_score=settings.min_score,
    )
    return service, store


def create_app(service: DocumentService | None = None) -> FastAPI:
    """Cria a aplicação. Nos testes, recebe um serviço com dependências falsas."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = None
        if service is None:
            app.state.service, store = build_service(get_settings())
        else:
            app.state.service = service
        yield
        if hasattr(store, "close"):
            store.close()

    app = FastAPI(
        title="AI Document Assistant",
        description="Faça perguntas sobre seus documentos e receba respostas com citações.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
