-- {dimension} é substituído pela dimensão do modelo de embeddings configurado.
CREATE TABLE IF NOT EXISTS documents (
    id           UUID PRIMARY KEY,
    filename     TEXT        NOT NULL,
    content_type TEXT        NOT NULL,
    chunk_count  INTEGER     NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    document_id UUID    NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content     TEXT    NOT NULL,
    page        INTEGER,
    embedding   VECTOR({dimension}) NOT NULL,
    PRIMARY KEY (document_id, chunk_index)
);

-- Índice HNSW: busca aproximada de vizinhos mais próximos em tempo sublinear.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
