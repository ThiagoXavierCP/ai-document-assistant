import pytest

from app.ingestion.loaders import UnsupportedFileError
from app.services.documents import NOT_FOUND_MESSAGE, DocumentService
from app.store.memory import InMemoryVectorStore
from tests.fakes import FakeEmbedder, FakeGenerator, make_pdf

CONTRATO = """\
Cláusula 1. O prazo de entrega dos equipamentos é de 30 dias corridos após a assinatura.

Cláusula 2. O pagamento será feito em duas parcelas iguais, por boleto bancário.

Cláusula 3. O cancelamento sem multa pode ser pedido em até 7 dias.
"""


@pytest.fixture
def generator():
    return FakeGenerator()


@pytest.fixture
def service(generator):
    return DocumentService(
        InMemoryVectorStore(),
        FakeEmbedder(),
        generator,
        chunk_size=120,
        chunk_overlap=0,
        top_k=2,
        min_score=0.2,
    )


def test_indexa_documento_em_trechos(service):
    document = service.ingest("contrato.txt", "text/plain", CONTRATO.encode())

    assert document.filename == "contrato.txt"
    assert document.chunk_count == 3
    assert service.list_documents() == [document]


def test_trechos_de_pdf_guardam_a_pagina(service, generator):
    service.ingest(
        "manual.pdf", "application/pdf", make_pdf(["Instalacao do roteador", "Garantia de um ano"])
    )

    service.ask("Qual a garantia?")

    _, sources = generator.calls[0]
    assert sources[0].chunk.page == 2
    assert "Garantia" in sources[0].chunk.text


def test_pergunta_usa_os_trechos_mais_relevantes(service, generator):
    service.ingest("contrato.txt", "text/plain", CONTRATO.encode())

    answer = service.ask("Qual o prazo de entrega dos equipamentos?")

    question, sources = generator.calls[0]
    assert question == "Qual o prazo de entrega dos equipamentos?"
    assert "prazo de entrega" in sources[0].chunk.text
    assert answer.answered_from_documents is True
    assert answer.citations[0].filename == "contrato.txt"


def test_sem_trecho_relevante_nao_chama_o_modelo(service, generator):
    service.ingest("contrato.txt", "text/plain", CONTRATO.encode())

    answer = service.ask("Receita de bolo de chocolate")

    assert generator.calls == []
    assert answer.text == NOT_FOUND_MESSAGE
    assert answer.answered_from_documents is False


def test_sem_documentos_nao_chama_o_modelo(service, generator):
    assert service.ask("Qualquer pergunta").answered_from_documents is False
    assert generator.calls == []


def test_top_k_da_requisicao_tem_prioridade(service, generator):
    service.ingest("contrato.txt", "text/plain", CONTRATO.encode())

    service.ask("cláusula prazo pagamento cancelamento", top_k=1)

    assert len(generator.calls[0][1]) == 1


def test_arquivo_invalido_nao_e_indexado(service):
    with pytest.raises(UnsupportedFileError):
        service.ingest("planilha.xlsx", "application/vnd.ms-excel", b"...")

    assert service.list_documents() == []


def test_remover_documento(service):
    document = service.ingest("contrato.txt", "text/plain", CONTRATO.encode())

    assert service.delete_document(document.id) is True
    assert service.list_documents() == []
