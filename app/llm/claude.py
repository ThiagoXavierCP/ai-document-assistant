"""Gera respostas com Claude a partir dos trechos recuperados, com citações verificáveis.

Cada trecho é enviado como um bloco `document` com citações habilitadas. Assim a API
devolve, para cada afirmação, o texto exato do trecho que a sustenta. A citação não
depende de o modelo "lembrar" de escrever [1], [2]: ela vem estruturada na resposta.
"""

import logging
from typing import Any

import anthropic

from app.domain import Citation, SearchResult
from app.llm.base import GeneratedAnswer, LLMError

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Você é um assistente que responde perguntas usando somente os documentos fornecidos.

- Baseie cada afirmação nos documentos e cite-os. Não use conhecimento externo.
- Se os documentos não trazem a resposta, diga isso claramente em uma frase e não invente.
- Responda no mesmo idioma da pergunta, de forma direta e objetiva.
- Quando a pergunta pede uma lista, valores ou prazos, apresente-os de forma organizada.
"""

MISSING_KEY_MESSAGE = (
    "Chave da API da Anthropic não configurada. "
    "Defina ANTHROPIC_API_KEY no arquivo .env e reinicie a aplicação."
)


class ClaudeAnswerGenerator:
    def __init__(
        self,
        client: anthropic.Anthropic | None,
        model: str,
        effort: str = "medium",
        max_tokens: int = 4096,
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens

    def generate(self, question: str, sources: list[SearchResult]) -> GeneratedAnswer:
        if self._client is None:
            raise LLMError(MISSING_KEY_MESSAGE)
        try:
            response = self._client.beta.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                output_config={"effort": self._effort},
                # Se um classificador de segurança recusar por engano, a API refaz a
                # chamada em outro modelo automaticamente, dentro da mesma requisição.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": build_content(question, sources)}],
            )
        except anthropic.RateLimitError as exc:
            raise LLMError("Limite de uso da API atingido. Tente novamente em instantes.") from exc
        except anthropic.AuthenticationError as exc:
            raise LLMError("Credencial da API da Anthropic inválida ou ausente.") from exc
        except anthropic.APIStatusError as exc:
            logger.exception("Erro da API da Anthropic (request_id=%s)", exc.request_id)
            raise LLMError(f"Erro ao consultar o modelo (HTTP {exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Não foi possível conectar à API da Anthropic.") from exc

        if response.stop_reason == "refusal":
            raise LLMError("O modelo não pôde responder a esta pergunta.")
        if response.stop_reason == "max_tokens":
            logger.warning("Resposta truncada em max_tokens=%s", self._max_tokens)

        return parse_response(response.content, sources)


def build_content(question: str, sources: list[SearchResult]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": source.chunk.text},
            "title": _source_title(number, source),
            "citations": {"enabled": True},
        }
        for number, source in enumerate(sources, start=1)
    ]
    content.append({"type": "text", "text": question})
    return content


def parse_response(blocks: list[Any], sources: list[SearchResult]) -> GeneratedAnswer:
    """Monta o texto final com marcadores [n] e a lista de citações.

    Com citações habilitadas, a resposta vem dividida em vários blocos de texto; os que
    se apoiam em um documento trazem `citations` com o índice do documento e o trecho citado.
    """
    parts: list[str] = []
    citations: list[Citation] = []
    seen: set[tuple[int, str]] = set()

    for block in blocks:
        if getattr(block, "type", None) != "text":
            continue  # ignora blocos de raciocínio, fallback etc.
        parts.append(block.text)

        numbers: list[int] = []
        for citation in getattr(block, "citations", None) or []:
            index = getattr(citation, "document_index", None)
            if index is None or not 0 <= index < len(sources):
                continue
            number = index + 1
            if number not in numbers:
                numbers.append(number)
            key = (number, citation.cited_text)
            if key not in seen:
                seen.add(key)
                source = sources[index]
                citations.append(
                    Citation(
                        source_number=number,
                        filename=source.filename,
                        page=source.chunk.page,
                        quote=citation.cited_text.strip(),
                    )
                )
        if numbers:
            parts.append("".join(f"[{n}]" for n in numbers))

    return GeneratedAnswer(text="".join(parts).strip(), citations=citations)


def _source_title(number: int, source: SearchResult) -> str:
    page = f", página {source.chunk.page}" if source.chunk.page else ""
    return f"[{number}] {source.filename}{page}"
