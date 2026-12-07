# AI Document Assistant

Assistente que responde perguntas sobre os seus documentos (contratos, manuais, políticas internas) e mostra **o trecho exato de onde cada informação saiu**. Se a resposta não está nos documentos, ele diz que não sabe em vez de inventar.

[![CI](https://github.com/ThiagoXavierCP/ai-document-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ThiagoXavierCP/ai-document-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791?logo=postgresql&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude-D97757)

## O problema

Em qualquer empresa, a resposta para "qual é a multa de cancelamento?" ou "qual o prazo de atendimento de um chamado crítico?" está em algum PDF. Encontrá-la toma tempo, e um chatbot genérico pode responder com segurança algo que não está escrito em lugar nenhum.

Este projeto implementa **RAG (Retrieval-Augmented Generation)**: primeiro busca os trechos relevantes nos documentos da empresa, depois pede ao modelo uma resposta baseada **apenas** nesses trechos, com citações verificáveis.

### Exemplo

Com o [contrato de exemplo](examples/contrato-exemplo.md) indexado (resposta ilustrativa, resumida):

```http
POST /ask
{ "question": "Quanto custa cancelar o contrato no primeiro ano?" }
```

```json
{
  "answer": "O cancelamento antes de 12 meses de vigência gera multa equivalente a uma mensalidade[1], que é de R$ 4.800,00[2]. É preciso avisar com 30 dias de antecedência[1].",
  "answered_from_documents": true,
  "citations": [
    { "source": 1, "filename": "contrato-exemplo.md", "page": null,
      "quote": "O cancelamento antes de 12 meses de vigência gera multa equivalente a uma mensalidade." },
    { "source": 2, "filename": "contrato-exemplo.md", "page": null,
      "quote": "O valor mensal dos serviços é de R$ 4.800,00, pago por boleto bancário até o dia 10 de cada mês." }
  ],
  "sources": [ { "number": 1, "filename": "contrato-exemplo.md", "page": null, "score": 0.71, "excerpt": "..." } ]
}
```

## Como funciona

```mermaid
flowchart LR
    subgraph Indexação
        A[PDF / TXT / MD] --> B[Extrai texto<br/>por página]
        B --> C[Divide em trechos<br/>com sobreposição]
        C --> D[Gera embeddings<br/>fastembed, local]
        D --> E[(PostgreSQL<br/>+ pgvector)]
    end
    subgraph Pergunta
        Q[Pergunta] --> F[Embedding<br/>da pergunta]
        F --> G[Busca por similaridade<br/>índice HNSW]
        E --> G
        G --> H{Algum trecho<br/>relevante?}
        H -- não --> I[Responde que<br/>não encontrou]
        H -- sim --> J[Claude responde<br/>com citações]
    end
```

## Decisões técnicas

**Citações nativas da API, não "por instrução".** Cada trecho recuperado é enviado ao Claude como um bloco `document` com `citations` habilitado. A API devolve, junto com o texto, o trecho literal que sustenta cada afirmação. Isso é mais confiável do que pedir no prompt para o modelo escrever `[1]`: a citação vem estruturada e aponta para um texto que existe de fato no documento.

**Não chama o modelo quando não há contexto.** Se nenhum trecho passa do limite de similaridade (`MIN_SCORE`), a API responde que não encontrou a informação sem chamar o modelo. Isso evita resposta inventada e economiza custo e latência.

**Embeddings locais.** O [fastembed](https://github.com/qdrant/fastembed) roda o modelo `paraphrase-multilingual-MiniLM-L12-v2` (ONNX, CPU) dentro da própria aplicação: sem chave extra, sem custo por documento e com bom resultado em português. O modelo é baixado no build da imagem Docker.

**pgvector em vez de um banco vetorial separado.** Documentos, trechos e vetores ficam no mesmo PostgreSQL, numa única transação: ou o documento entra inteiro, ou não entra. O índice HNSW com distância de cosseno mantém a busca rápida conforme o volume cresce, e não é preciso operar mais um serviço.

**Trechos com sobreposição, respeitando a estrutura.** O texto é quebrado primeiro por parágrafo, depois por linha, frase e palavra, só até caber no tamanho máximo. Trechos vizinhos compartilham um pedaço do texto para que uma informação na fronteira não seja cortada ao meio. O número da página do PDF é preservado e aparece na citação.

**Camadas desacopladas por interfaces.** `Embedder`, `VectorStore` e `AnswerGenerator` são `Protocol`s. A mesma regra de negócio roda com pgvector ou em memória, e os testes substituem o modelo de embeddings e o Claude por dublês determinísticos, sem rede e sem custo.

**Resiliência na chamada ao modelo.** Erros da API (limite de uso, credencial, indisponibilidade, rede) viram mensagens claras com HTTP 502. O fallback do lado do servidor (`fallbacks: "default"`) refaz a chamada em outro modelo, dentro da mesma requisição, caso um classificador de segurança recuse a pergunta por engano.

## Stack

- **Python 3.12**, **FastAPI**, **Pydantic** / **pydantic-settings**
- **Claude** (SDK oficial `anthropic`) com citações
- **PostgreSQL 16 + pgvector** (índice HNSW), **psycopg 3** com pool de conexões
- **fastembed** (ONNX) para embeddings locais e **pypdf** para leitura de PDF
- **Pytest**, **Testcontainers** (PostgreSQL real nos testes de integração), **pytest-cov**
- **Ruff** (lint e formatação), **Docker**, **GitHub Actions**

## Como rodar

### Antes de começar: chave da API e custos

As respostas são geradas pela **API da Anthropic, que é paga por uso**. Para fazer perguntas, você precisa de uma chave própria:

1. Crie uma conta em [console.anthropic.com](https://console.anthropic.com/). Ela é separada da assinatura do claude.ai: um plano Pro ou Max **não** inclui uso da API.
2. Adicione créditos pré-pagos em *Billing*. O uso é descontado desses créditos, e não há cobrança automática além deles, a menos que você ative a recarga automática.
3. Gere uma chave em *API Keys* e coloque em `ANTHROPIC_API_KEY` no arquivo `.env`.

| O que | Custo |
|---|---|
| Indexar documentos e fazer a busca (embeddings locais, PostgreSQL) | Grátis, roda na sua máquina |
| Rodar os testes (`pytest`) | Grátis: usam dublês e não chamam a API |
| Cada pergunta respondida pelo Claude | Cobrada por tokens. Na ordem de centavos de dólar com o modelo padrão (`claude-opus-5-5`); bem menos com `CLAUDE_MODEL=claude-haiku-5-5`. Preços atuais em [anthropic.com/pricing](https://www.anthropic.com/pricing) |

**Sem chave, a aplicação funciona parcialmente:** ela sobe, aceita documentos e faz a busca. Só o `/ask` responde com um aviso pedindo a configuração da chave. Nada é enviado à Anthropic e nada é cobrado.

> Se publicar esta aplicação na internet com a sua chave, cada pergunta de qualquer visitante é cobrada da sua conta. Defina um limite de gastos no Console antes.

### Com Docker (recomendado)

```bash
cp .env.example .env        # preencha ANTHROPIC_API_KEY
docker compose up --build
```

- Interface web: http://localhost:8000
- Documentação interativa (Swagger): http://localhost:8000/docs

### Localmente, sem banco

O modo `memory` guarda tudo em memória e dispensa o PostgreSQL. É útil para experimentar.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[embeddings,dev]"
cp .env.example .env                                 # preencha ANTHROPIC_API_KEY
uvicorn app.main:app --reload
```

### Experimentando pela API

```bash
curl -F "file=@examples/contrato-exemplo.md" http://localhost:8000/documents

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Qual o prazo para atender um chamado crítico?"}'
```

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/documents` | Envia e indexa um arquivo PDF, TXT ou MD (até 10 MB) |
| `GET` | `/documents` | Lista os documentos indexados |
| `DELETE` | `/documents/{id}` | Remove um documento e todos os seus trechos |
| `POST` | `/ask` | Responde uma pergunta com citações e as fontes usadas |
| `GET` | `/health` | Verificação de saúde |

## Testes

```bash
pytest --cov
```

- **Unitários:** divisão em trechos, leitura de PDF/TXT/MD (inclusive arquivos em `cp1252` salvos pelo Windows), busca vetorial, montagem da resposta com citações e tratamento de erros da API do Claude.
- **API:** todos os endpoints com `TestClient`, incluindo validação (422), arquivo grande (413), documento inexistente (404) e falha do modelo (502).
- **Integração:** o `PgVectorStore` roda contra um PostgreSQL com pgvector de verdade, criado pelo Testcontainers. O teste verifica a ordenação por similaridade, a remoção em cascata e a atomicidade da inserção. Sem Docker, esses testes são ignorados.

O CI roda lint, formatação, todos os testes com cobertura mínima de 90% e o build da imagem Docker a cada push.

## Estrutura

```
app/
├── api/          rotas FastAPI e schemas de entrada e saída
├── ingestion/    leitura de arquivos e divisão em trechos
├── embeddings/   interface Embedder e implementação com fastembed
├── store/        interface VectorStore, implementações em memória e pgvector
├── llm/          geração da resposta com Claude e citações
├── services/     casos de uso: indexar e perguntar
├── static/       interface web
├── config.py     configuração por variáveis de ambiente
└── main.py       montagem da aplicação
tests/
├── unit/         testes rápidos, sem rede
└── integration/  PostgreSQL real via Testcontainers
```

## Próximos passos

- Busca híbrida (vetorial + full-text do PostgreSQL) para termos exatos, como números de cláusula
- Reranking dos trechos recuperados antes de enviar ao modelo
- Histórico de conversa para perguntas de acompanhamento
- Autenticação e separação de documentos por cliente (multi-tenant)
- OCR para PDFs escaneados

---

Desenvolvido por [Thiago Xavier](https://www.linkedin.com/in/thiagoxaviercp/).
