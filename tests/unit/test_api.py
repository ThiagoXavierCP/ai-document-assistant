from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.llm.base import LLMError
from app.main import create_app
from app.services.documents import DocumentService
from app.store.memory import InMemoryVectorStore
from tests.fakes import FakeEmbedder, FakeGenerator

POLITICA = "Política de reembolso: o cliente pode pedir reembolso integral em até 7 dias."


def _client(generator=None, max_upload_mb=10):
    service = DocumentService(
        InMemoryVectorStore(), FakeEmbedder(), generator or FakeGenerator(), min_score=0.2
    )
    app = create_app(service)
    app.dependency_overrides[get_settings] = lambda: Settings(max_upload_mb=max_upload_mb)
    return TestClient(app)


@pytest.fixture
def client():
    with _client() as c:
        yield c


def _upload(client, name="politica.txt", data=None):
    data = POLITICA.encode() if data is None else data
    return client.post("/documents", files={"file": (name, data, "text/plain")})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_pagina_inicial_e_servida(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "AI Document Assistant" in response.text


def test_upload_lista_e_remove_documento(client):
    created = _upload(client)
    assert created.status_code == 201
    document = created.json()
    assert document["filename"] == "politica.txt"
    assert document["chunk_count"] == 1

    assert [d["id"] for d in client.get("/documents").json()] == [document["id"]]

    assert client.delete(f"/documents/{document['id']}").status_code == 204
    assert client.get("/documents").json() == []


def test_upload_de_formato_nao_suportado_retorna_422(client):
    response = _upload(client, name="foto.png", data=b"\x89PNG")

    assert response.status_code == 422
    assert "não suportado" in response.json()["detail"]


def test_upload_acima_do_limite_retorna_413():
    with _client(max_upload_mb=1) as client:
        response = _upload(client, data=b"a" * (1024 * 1024 + 1))

    assert response.status_code == 413


def test_remover_documento_inexistente_retorna_404(client):
    assert client.delete(f"/documents/{uuid4()}").status_code == 404


def test_pergunta_retorna_resposta_citacoes_e_fontes(client):
    _upload(client)

    response = client.post("/ask", json={"question": "Qual o prazo de reembolso?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answered_from_documents"] is True
    assert body["citations"][0]["source"] == 1
    assert body["citations"][0]["filename"] == "politica.txt"
    assert body["sources"][0]["number"] == 1
    assert 0 < body["sources"][0]["score"] <= 1


def test_pergunta_sem_documentos_responde_que_nao_encontrou(client):
    body = client.post("/ask", json={"question": "Qual o prazo de reembolso?"}).json()

    assert body["answered_from_documents"] is False
    assert body["citations"] == []


@pytest.mark.parametrize("payload", [{}, {"question": "a"}, {"question": "ok?", "top_k": 50}])
def test_pergunta_invalida_retorna_422(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_falha_do_modelo_retorna_502():
    with _client(FakeGenerator(error=LLMError("Limite de uso da API atingido."))) as client:
        _upload(client)
        response = client.post("/ask", json={"question": "Qual o prazo de reembolso?"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Limite de uso da API atingido."
