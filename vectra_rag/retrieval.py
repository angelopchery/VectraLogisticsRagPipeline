"""Finding evidence: status-filtered vector search, optional hybrid search, reference expansion."""
import re
from collections import defaultdict

import numpy as np

from . import config
from .store import get_connection

# pgvector's <=> is cosine distance, so similarity = 1 - distance.
# The status filter sits inside the search: a deprecated article is never a candidate.
VECTOR_SQL = """
SELECT doc_id, title, status, content, 1 - (embedding <=> %(qvec)s) AS similarity
FROM kb_search_index
WHERE status = ANY(%(statuses)s)
ORDER BY embedding <=> %(qvec)s
LIMIT %(k)s
"""

# plainto_tsquery joins words with AND, so a full sentence would match nothing.
# Rewriting the ANDs as ORs lets ts_rank reward documents that match more of the words.
KEYWORD_SQL = """
WITH q AS (
    SELECT to_tsquery('english', replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')) AS query
)
SELECT doc_id, ts_rank(search_vector, q.query) AS rank
FROM kb_search_index, q
WHERE status = ANY(%(statuses)s) AND search_vector @@ q.query
ORDER BY rank DESC
LIMIT %(k)s
"""

FETCH_SQL = """
SELECT doc_id, title, status, content
FROM kb_search_index
WHERE doc_id = ANY(%s) AND status = 'current'
ORDER BY doc_id
"""


def embed_query(text: str) -> np.ndarray:
    response = config.openai_client().embeddings.create(model=config.EMBED_MODEL, input=[text])
    return np.array(response.data[0].embedding)


def _hit(row) -> dict:
    doc_id, title, status, content, similarity = row
    return {"doc_id": doc_id, "title": title, "status": status, "content": content,
            "similarity": float(similarity), "via": "search"}


def vector_search(qvec, k: int = config.TOP_K, statuses=("current",), conn=None) -> list[dict]:
    conn = conn or get_connection()
    rows = conn.execute(VECTOR_SQL, {"qvec": qvec, "statuses": list(statuses), "k": k}).fetchall()
    return [_hit(r) for r in rows]


def keyword_search(text: str, k: int = 50, statuses=("current",), conn=None) -> list[str]:
    conn = conn or get_connection()
    rows = conn.execute(KEYWORD_SQL, {"text": text, "statuses": list(statuses), "k": k}).fetchall()
    return [r[0] for r in rows]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank of d)."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def retrieve(question: str, k: int = config.TOP_K, mode: str = "vector", statuses=("current",)) -> list[dict]:
    qvec = embed_query(question)
    if mode == "vector":
        return vector_search(qvec, k=k, statuses=statuses)
    if mode == "hybrid":
        # The corpus is tiny, so both lists can cover every eligible chunk.
        # At scale, take the top ~50 from each list before fusing.
        by_vector = vector_search(qvec, k=50, statuses=statuses)
        by_keyword = keyword_search(question, k=50, statuses=statuses)
        fused = rrf_fuse([[h["doc_id"] for h in by_vector], by_keyword])
        lookup = {h["doc_id"]: h for h in by_vector}
        return [lookup[d] for d in fused[:k] if d in lookup]
    raise ValueError(f"unknown retrieval mode: {mode}")


def fetch_current(doc_ids, conn=None) -> list[dict]:
    """Fetch articles by id. Only current articles are returned, so a reference can't revive a retired one."""
    if not doc_ids:
        return []
    conn = conn or get_connection()
    rows = conn.execute(FETCH_SQL, (sorted(doc_ids),)).fetchall()
    return [{"doc_id": r[0], "title": r[1], "status": r[2], "content": r[3], "similarity": None, "via": None}
            for r in rows]


# ---------------------------------------------------------------- reference expansion

KB_REFERENCE = re.compile(r"\bKB-\d{3}\b")
POLICY_LINKS = [
    (re.compile(r"\bP1\b"), "KB-003"),  # what a P1 requires (phone ext. 4357 as well as the ticket) is defined in KB-003
]


def expand_references(hits: list[dict], fetch=fetch_current) -> list[dict]:
    """Add the articles the top hit depends on: ones it names (KB-001) and policy articles for terms it uses (P1)."""
    if not hits:
        return hits
    top = hits[0]
    wanted = set(KB_REFERENCE.findall(top["content"]))
    wanted |= {doc_id for pattern, doc_id in POLICY_LINKS if pattern.search(top["content"])}
    wanted -= {h["doc_id"] for h in hits}
    if not wanted:
        return hits
    extra = [{**e, "via": f"referenced by {top['doc_id']}"} for e in fetch(wanted)]
    return hits + extra
