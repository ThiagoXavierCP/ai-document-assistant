from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuração lida de variáveis de ambiente (ou de um arquivo .env)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Onde os trechos e embeddings ficam guardados.
    vector_store: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/docs"

    # Embeddings locais via fastembed. O modelo padrão é multilíngue (inclui português).
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dimension: int = 384

    # Geração da resposta. A chave vem da variável ANTHROPIC_API_KEY (ou do .env).
    anthropic_api_key: str | None = None
    claude_model: str = "claude-opus-5-5"
    claude_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_answer_tokens: int = 4096

    # Divisão dos documentos em trechos.
    chunk_size: int = Field(default=1000, ge=200)
    chunk_overlap: int = Field(default=150, ge=0)

    # Busca.
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.25, ge=-1.0, le=1.0)

    max_upload_mb: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
