"""Testa o PgVectorStore contra um PostgreSQL real com pgvector, criado via Testcontainers."""

import pytest

from app.domain import Chunk, Document

pytestmark = pytest.mark.integration

DIMENSION = 3


def _docker_available() -> bool:
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


@pytest.fixture(scope="module")
def database_url():
    if not _docker_available():
        pytest.skip("Docker indisponível: teste de integração ignorado")
    from testcontainers.postgres import PostgresContainer

    with PostgresContainer("pgvector/pgvector:pg16", driver=None) as postgres:
        yield postgres.get_connection_url()


@pytest.fixture
def store(database_url):
    import psycopg

    from app.store.pgvector_store import PgVectorStore

    store = PgVectorStore(database_url, DIMENSION)
    yield store
    store.close()
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("TRUNCATE documents CASCADE")


def _add(store, filename, vectors, page=None):
    document = Document(filename=filename, content_type="text/plain", chunk_count=len(vectors))
    chunks = [Chunk(document.id, i, f"{filename} {i}", page) for i in range(len(vectors))]
    store.add(document, chunks, vectors)
    return document


def test_busca_por_similaridade_de_cosseno(store):
    _add(store, "a.txt", [[1, 0, 0], [0, 1, 0]], page=4)
    _add(store, "b.txt", [[0.7, 0.7, 0]])

    results = store.search([1, 0.1, 0], top_k=2)

    assert [r.chunk.text for r in results] == ["a.txt 0", "b.txt 0"]
    assert results[0].chunk.page == 4
    assert results[0].score == pytest.approx(0.995, abs=1e-3)


def test_lista_e_remove_documento_com_os_trechos(store):
    kept = _add(store, "fica.txt", [[1, 0, 0]])
    removed = _add(store, "sai.txt", [[1, 0, 0]])

    assert {d.id for d in store.list_documents()} == {kept.id, removed.id}
    assert store.delete_document(removed.id) is True
    assert store.delete_document(removed.id) is False
    assert {r.filename for r in store.search([1, 0, 0], top_k=10)} == {"fica.txt"}


def test_insercao_e_atomica(store):
    document = Document(filename="x.txt", content_type="text/plain", chunk_count=2)
    chunks = [Chunk(document.id, 0, "ok"), Chunk(document.id, 0, "índice duplicado")]

    with pytest.raises(Exception):  # noqa: B017 - violação de chave primária
        store.add(document, chunks, [[1, 0, 0], [0, 1, 0]])

    assert store.list_documents() == []
