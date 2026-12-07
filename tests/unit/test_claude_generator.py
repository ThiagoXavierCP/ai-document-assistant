from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import anthropic
import httpx
import pytest

from app.domain import Chunk, SearchResult
from app.llm.base import LLMError
from app.llm.claude import ClaudeAnswerGenerator, build_content, parse_response


def _source(text, filename="contrato.pdf", page=3):
    return SearchResult(Chunk(uuid4(), 0, text, page), filename, 0.8)


def _text(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


def _cite(index, quote):
    return SimpleNamespace(type="char_location", document_index=index, cited_text=quote)


def _response(content, stop_reason="end_turn"):
    return SimpleNamespace(content=content, stop_reason=stop_reason)


def _api_error(cls, status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("erro", response=httpx.Response(status, request=request), body=None)


SOURCES = [_source("O prazo de entrega é de 30 dias."), _source("Multa de 2%.", "anexo.txt", None)]


def test_envia_cada_trecho_como_documento_com_citacoes():
    content = build_content("Qual o prazo?", SOURCES)

    assert [block["type"] for block in content] == ["document", "document", "text"]
    assert content[0]["citations"] == {"enabled": True}
    assert content[0]["source"]["data"] == "O prazo de entrega é de 30 dias."
    assert content[0]["title"] == "[1] contrato.pdf, página 3"
    assert content[1]["title"] == "[2] anexo.txt"
    assert content[-1] == {"type": "text", "text": "Qual o prazo?"}


def test_monta_resposta_com_marcadores_e_citacoes():
    blocks = [
        SimpleNamespace(type="thinking", thinking=""),
        _text("O prazo é de "),
        _text("30 dias", [_cite(0, "O prazo de entrega é de 30 dias.")]),
        _text(", com multa de 2% em atraso", [_cite(1, "Multa de 2%.")]),
        _text("."),
    ]

    answer = parse_response(blocks, SOURCES)

    assert answer.text == "O prazo é de 30 dias[1], com multa de 2% em atraso[2]."
    assert [(c.source_number, c.filename, c.page) for c in answer.citations] == [
        (1, "contrato.pdf", 3),
        (2, "anexo.txt", None),
    ]


def test_nao_repete_citacao_identica():
    blocks = [
        _text("A", [_cite(0, "O prazo de entrega é de 30 dias.")]),
        _text(" B", [_cite(0, "O prazo de entrega é de 30 dias.")]),
    ]

    assert len(parse_response(blocks, SOURCES).citations) == 1


def test_ignora_indice_de_documento_invalido():
    answer = parse_response([_text("X", [_cite(7, "?")])], SOURCES)

    assert answer.text == "X"
    assert answer.citations == []


def test_chama_a_api_com_modelo_esforco_e_fallback():
    client = MagicMock()
    client.beta.messages.create.return_value = _response(
        [_text("30 dias", [_cite(0, "O prazo de entrega é de 30 dias.")])]
    )
    generator = ClaudeAnswerGenerator(client, model="claude-opus-5-5", effort="medium")

    answer = generator.generate("Qual o prazo?", SOURCES)

    kwargs = client.beta.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["output_config"] == {"effort": "medium"}
    assert kwargs["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in kwargs["betas"]
    assert answer.text == "30 dias[1]"


def test_sem_chave_configurada_avisa_como_configurar():
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        ClaudeAnswerGenerator(None, model="m").generate("?", SOURCES)


def test_recusa_do_modelo_vira_llm_error():
    client = MagicMock()
    client.beta.messages.create.return_value = _response([], stop_reason="refusal")

    with pytest.raises(LLMError):
        ClaudeAnswerGenerator(client, model="m").generate("?", SOURCES)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (_api_error(anthropic.RateLimitError, 429), "Limite de uso"),
        (_api_error(anthropic.AuthenticationError, 401), "Credencial"),
        (_api_error(anthropic.InternalServerError, 500), "HTTP 500"),
        (anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")), "conectar"),
    ],
)
def test_erros_da_api_viram_llm_error_com_mensagem_clara(error, message):
    client = MagicMock()
    client.beta.messages.create.side_effect = error

    with pytest.raises(LLMError, match=message):
        ClaudeAnswerGenerator(client, model="m").generate("?", SOURCES)
