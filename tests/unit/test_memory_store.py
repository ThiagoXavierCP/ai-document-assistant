import pytest

from app.domain import Chunk, Document
from app.store.memory import InMemoryVectorStore


def _add(store, filename, vectors):
    document = Document(filename=filename, content_type="text/plain", chunk_count=len(vectors))
    chunks = [Chunk(document.id, i, f"{filename} trecho {i}") for i in range(len(vectors))]
    store.add(document, chunks, vectors)
    return document


def test_busca_ordena_por_similaridade():
    store = InMemoryVectorStore()
    _add(store, "a.txt", [[1.0, 0.0], [0.0, 1.0]])
    _add(store, "b.txt", [[0.7, 0.7]])

    results = store.search([1.0, 0.1], top_k=3)

    assert [r.chunk.text for r in results] == ["a.txt trecho 0", "b.txt trecho 0", "a.txt trecho 1"]
    assert results[0].score == pytest.approx(0.995, abs=1e-3)
    assert results[0].filename == "a.txt"


def test_respeita_top_k():
    store = InMemoryVectorStore()
    _add(store, "a.txt", [[1.0, 0.0]] * 10)

    assert len(store.search([1.0, 0.0], top_k=4)) == 4


def test_remover_documento_remove_os_trechos():
    store = InMemoryVectorStore()
    kept = _add(store, "fica.txt", [[1.0, 0.0]])
    removed = _add(store, "sai.txt", [[1.0, 0.0]])

    assert store.delete_document(removed.id) is True
    assert [d.id for d in store.list_documents()] == [kept.id]
    assert {r.filename for r in store.search([1.0, 0.0], top_k=10)} == {"fica.txt"}


def test_remover_documento_inexistente_retorna_false():
    store = InMemoryVectorStore()
    document = Document(filename="x.txt", content_type="text/plain", chunk_count=0)

    assert store.delete_document(document.id) is False


def test_exige_um_embedding_por_trecho():
    store = InMemoryVectorStore()
    document = Document(filename="x.txt", content_type="text/plain", chunk_count=1)

    with pytest.raises(ValueError):
        store.add(document, [Chunk(document.id, 0, "texto")], [])
