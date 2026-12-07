import pytest

from app.ingestion.chunker import split_text


def test_texto_curto_vira_um_unico_trecho():
    assert split_text("Contrato de prestação de serviços.", chunk_size=200, overlap=20) == [
        "Contrato de prestação de serviços."
    ]


def test_texto_vazio_nao_gera_trechos():
    assert split_text("   \n\n  ", chunk_size=200, overlap=20) == []


def test_nenhum_trecho_passa_do_tamanho_maximo():
    text = "\n\n".join(f"Parágrafo {i}. " + "palavra " * 40 for i in range(30))
    chunks = split_text(text, chunk_size=300, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)


def test_prefere_quebrar_entre_paragrafos():
    first = "Cláusula 1. O prazo de entrega é de 30 dias."
    second = "Cláusula 2. O pagamento é feito em duas parcelas."
    chunks = split_text(f"{first}\n\n{second}", chunk_size=60, overlap=0)

    assert chunks == [first, second]


def test_trechos_vizinhos_se_sobrepoem():
    sentences = [f"Frase número {i} do documento." for i in range(40)]
    chunks = split_text(" ".join(sentences), chunk_size=200, overlap=60)

    for previous, current in zip(chunks, chunks[1:], strict=False):
        last_words = previous.split()[-3:]
        assert " ".join(last_words) in current


def test_palavra_gigante_e_cortada_sem_loop_infinito():
    chunks = split_text("a" * 2500, chunk_size=1000, overlap=100)

    # O último trecho carrega 100 caracteres de sobreposição do anterior.
    assert [len(c) for c in chunks] == [1000, 1000, 600]


def test_normaliza_espacos_e_quebras_de_linha():
    assert split_text("Linha  um\r\n\r\n\r\n\r\nLinha\tdois", chunk_size=200, overlap=0) == [
        "Linha um\n\nLinha dois"
    ]


def test_overlap_maior_que_trecho_e_invalido():
    with pytest.raises(ValueError):
        split_text("texto", chunk_size=100, overlap=100)
