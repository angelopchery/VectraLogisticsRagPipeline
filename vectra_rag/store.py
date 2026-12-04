"""Postgres + pgvector: schema, connection handling, embedding and idempotent ingestion."""
import psycopg
from pgvector.psycopg import register_vector

from . import config
from .kb import chunk_article, content_hash

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id          text PRIMARY KEY,
    title           text NOT NULL,
    status          text NOT NULL,
    effective_date  date NOT NULL,
    owner           text,
    superseded_by   text,
    supersedes      text,
    source_path     text NOT NULL,
    content_hash    text NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id        text PRIMARY KEY,
    doc_id          text NOT NULL REFERENCES kb_documents(doc_id) ON DELETE CASCADE,
    chunk_index     int  NOT NULL,
    content         text NOT NULL,
    token_count     int  NOT NULL,
    embed_model     text NOT NULL,
    embedding       vector({config.EMBED_DIM}) NOT NULL,
    search_vector   tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX IF NOT EXISTS kb_documents_status_idx ON kb_documents (status);
CREATE INDEX IF NOT EXISTS kb_chunks_doc_idx       ON kb_chunks (doc_id);
CREATE INDEX IF NOT EXISTS kb_chunks_fts_idx       ON kb_chunks USING gin (search_vector);

CREATE OR REPLACE VIEW kb_search_index AS
SELECT c.chunk_id, c.doc_id, d.title, d.status, d.effective_date, d.superseded_by,
       c.content, c.token_count, c.embed_model, c.embedding, c.search_vector
FROM kb_chunks c
JOIN kb_documents d USING (doc_id);
"""

_shared = None


def connect(autocommit: bool = False) -> psycopg.Connection:
    """A new connection. Use it directly when you need your own transaction."""
    conn = psycopg.connect(config.DATABASE_URL, autocommit=autocommit,
                           connect_timeout=config.DB_CONNECT_TIMEOUT)
    register_vector(conn)
    return conn


def get_connection() -> psycopg.Connection:
    """The shared autocommit connection used for searches.

    It is reopened automatically if it was closed or broke (for example the database restarted),
    so a long-running kernel or service recovers on its own once the database is back.
    """
    global _shared
    if _shared is None or _shared.closed or _shared.broken:
        _shared = connect(autocommit=True)
    return _shared


def close_connection() -> None:
    global _shared
    if _shared is not None and not _shared.closed:
        _shared.close()
    _shared = None


def create_schema() -> None:
    with psycopg.connect(config.DATABASE_URL, autocommit=True,
                         connect_timeout=config.DB_CONNECT_TIMEOUT) as conn:
        conn.execute(SCHEMA_SQL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = config.openai_client().embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def ingest(articles: list[dict]) -> list[dict]:
    """Sync the database with the KB folder. Safe to run any number of times.

    * new or changed article (content hash differs): embed it and replace its chunk
    * unchanged article: no embedding call, only metadata such as `status` is refreshed
    * article removed from the folder, or now quarantined: deleted, chunks included

    Everything is written in one transaction, so a failure halfway leaves the previous index untouched.
    `articles` must already carry a governance `decision` (see kb.apply_governance).
    """
    keep = [a for a in articles if a["decision"] in ("active", "retired")]
    report = [{"doc_id": a["doc_id"], "action": "quarantined", "detail": a["reason"]}
              for a in articles if a["decision"] == "quarantined"]

    with connect() as conn:
        stored = dict(conn.execute("SELECT doc_id, content_hash FROM kb_documents").fetchall())

        changed = [a for a in keep if stored.get(a["doc_id"]) != content_hash(a)]
        chunks = [c for a in changed for c in chunk_article(a)]
        vectors = embed_texts([c["content"] for c in chunks])  # one batched API call

        with conn.transaction():
            for a in keep:
                conn.execute(
                    """
                    INSERT INTO kb_documents (doc_id, title, status, effective_date, owner,
                                              superseded_by, supersedes, source_path, content_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title = EXCLUDED.title, status = EXCLUDED.status,
                        effective_date = EXCLUDED.effective_date, owner = EXCLUDED.owner,
                        superseded_by = EXCLUDED.superseded_by, supersedes = EXCLUDED.supersedes,
                        source_path = EXCLUDED.source_path, content_hash = EXCLUDED.content_hash,
                        ingested_at = now()
                    """,
                    (a["doc_id"], a["title"], a["status"], a["effective_date"], a.get("owner"),
                     a.get("superseded_by"), a.get("supersedes"), a["source_path"], content_hash(a)),
                )

            for a in changed:
                conn.execute("DELETE FROM kb_chunks WHERE doc_id = %s", (a["doc_id"],))
            for c, vec in zip(chunks, vectors):
                conn.execute(
                    """
                    INSERT INTO kb_chunks (chunk_id, doc_id, chunk_index, content, token_count, embed_model, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (c["chunk_id"], c["doc_id"], c["chunk_index"], c["content"], c["token_count"],
                     config.EMBED_MODEL, vec),
                )

            removed = conn.execute(
                "DELETE FROM kb_documents WHERE NOT (doc_id = ANY(%s)) RETURNING doc_id",
                ([a["doc_id"] for a in keep],),
            ).fetchall()

    changed_ids = {a["doc_id"] for a in changed}
    for a in keep:
        action = "embedded" if a["doc_id"] in changed_ids else "unchanged (metadata refreshed)"
        report.append({"doc_id": a["doc_id"], "action": action, "detail": f"status={a['status']}"})
    report += [{"doc_id": r[0], "action": "removed", "detail": "no longer in an approved state"} for r in removed]
    return sorted(report, key=lambda r: r["doc_id"])
