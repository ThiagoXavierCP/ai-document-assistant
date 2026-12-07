import pytest

from app.ingestion.loaders import EmptyDocumentError, UnsupportedFileError, load_pages
from tests.fakes import make_pdf


def test_le_txt_em_utf8():
    pages = load_pages("politica.txt", "Política de reembolso".encode())

    assert len(pages) == 1
    assert pages[0].text == "Política de reembolso"
    assert pages[0].number is None


def test_le_txt_salvo_pelo_windows_em_cp1252():
    pages = load_pages("antigo.txt", "Atenção: prazo de devolução".encode("cp1252"))

    assert pages[0].text == "Atenção: prazo de devolução"


def test_le_markdown():
    assert load_pages("README.MD", b"# Titulo\n\nTexto")[0].text == "# Titulo\n\nTexto"


def test_le_pdf_mantendo_numero_da_pagina():
    pages = load_pages("contrato.pdf", make_pdf(["Clausula primeira", "Clausula segunda"]))

    assert [p.number for p in pages] == [1, 2]
    assert "Clausula segunda" in pages[1].text


def test_ignora_paginas_sem_texto():
    pages = load_pages("misto.pdf", make_pdf(["", "Unica pagina com texto"]))

    assert [p.number for p in pages] == [2]


@pytest.mark.parametrize("filename", ["planilha.xlsx", "foto.png", "sem_extensao"])
def test_rejeita_formato_nao_suportado(filename):
    with pytest.raises(UnsupportedFileError):
        load_pages(filename, b"qualquer coisa")


def test_rejeita_pdf_corrompido():
    with pytest.raises(UnsupportedFileError):
        load_pages("quebrado.pdf", b"isto nao e um pdf")


def test_rejeita_documento_sem_texto():
    with pytest.raises(EmptyDocumentError):
        load_pages("vazio.txt", b"   \n  ")
