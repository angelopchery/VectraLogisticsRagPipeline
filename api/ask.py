"""HTTP endpoint for the web demo (deployed as a Vercel Python function).

GET  /api/ask   -> the knowledge base as the assistant sees it (governance decision per article)
POST /api/ask   -> {"question": "..."} -> the answer plus a trace of how it was produced

The assistant itself is unchanged: this file only calls vectra_rag.answer_with_trace().
It adds what a public demo needs: a per-visitor and a daily request limit, and a trace with
the model's raw output removed.
"""
import hashlib
import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vectra_rag import AssistantUnavailable, answer_with_trace, config  # noqa: E402
from vectra_rag.kb import apply_governance, load_kb  # noqa: E402
from vectra_rag.pipeline import enable_console_logging  # noqa: E402
from vectra_rag.store import connect  # noqa: E402

MAX_DEMO_CHARS = 500
PER_VISITOR_PER_HOUR = int(os.getenv("DEMO_LIMIT_PER_HOUR", "20"))
PER_DAY_TOTAL = int(os.getenv("DEMO_LIMIT_PER_DAY", "400"))

enable_console_logging()  # the pipeline logs only the redacted question

LIMITS_SQL = """
CREATE TABLE IF NOT EXISTS demo_requests (
    visitor  text        NOT NULL,
    asked_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS demo_requests_time_idx ON demo_requests (asked_at);
"""


def _visitor_id(headers) -> str:
    """A salted hash of the caller's IP: enough to count requests, without storing the address."""
    ip = (headers.get("x-forwarded-for") or headers.get("x-real-ip") or "unknown").split(",")[0].strip()
    salt = os.getenv("DEMO_SALT", "vectra-demo")
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:16]


def _within_limits(visitor: str) -> str | None:
    """Record the request and return an error message if a limit is exceeded."""
    with connect(autocommit=True) as conn:
        conn.execute(LIMITS_SQL)
        conn.execute("DELETE FROM demo_requests WHERE asked_at < now() - interval '2 days'")
        mine, total = conn.execute(
            """
            SELECT count(*) FILTER (WHERE visitor = %s AND asked_at > now() - interval '1 hour'),
                   count(*) FILTER (WHERE asked_at > now() - interval '1 day')
            FROM demo_requests
            """,
            (visitor,),
        ).fetchone()
        if mine >= PER_VISITOR_PER_HOUR:
            return f"This demo allows {PER_VISITOR_PER_HOUR} questions per hour per visitor. Please try again later."
        if total >= PER_DAY_TOTAL:
            return "The demo has reached its daily question limit. Please try again tomorrow."
        conn.execute("INSERT INTO demo_requests (visitor) VALUES (%s)", (visitor,))
    return None


def _titles() -> dict:
    with connect(autocommit=True) as conn:
        return dict(conn.execute("SELECT doc_id, title FROM kb_documents").fetchall())


def knowledge_base() -> dict:
    articles = apply_governance(load_kb())
    return {
        "documents": [
            {"doc_id": a["doc_id"], "title": a["title"], "status": a["status"],
             "decision": a["decision"], "reason": a["reason"], "superseded_by": a.get("superseded_by")}
            for a in articles
        ],
        "min_similarity": config.MIN_SIMILARITY,
        "chat_model": config.CHAT_MODEL,
    }


def ask(question: str) -> dict:
    result, trace = answer_with_trace(question)
    titles = _titles()
    return {
        "result": result,
        "titles": {doc_id: titles.get(doc_id, doc_id) for doc_id in
                   set(result["citations"]) | set(trace["evidence"]) | {d for d, _ in trace["retrieved"]}},
        "trace": {
            "question_redacted": trace["question_redacted"],
            "pii_masked": trace["pii_masked"],
            "retrieved": [{"doc_id": d, "similarity": s} for d, s in trace["retrieved"]],
            "best_similarity": trace["best_similarity"],
            "min_similarity": config.MIN_SIMILARITY,
            "evidence": trace["evidence"],
            "outcome": trace.get("outcome"),
            "dropped_citations": trace.get("dropped_citations", []),
            "escalations_added": trace.get("escalations_added", []),
            "latency_ms": trace.get("latency_ms"),
        },
    }


class handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        try:
            self._send(200, knowledge_base())
        except Exception:  # noqa: BLE001
            self._send(500, {"error": "Could not read the knowledge base."})

    def do_POST(self):
        try:
            length = int(self.headers.get("content-length") or 0)
            if length > 10_000:
                return self._send(413, {"error": "Request too large."})
            question = (json.loads(self.rfile.read(length) or b"{}").get("question") or "").strip()
        except (ValueError, AttributeError):
            return self._send(400, {"error": "Send JSON like {\"question\": \"...\"}."})

        if not question:
            return self._send(400, {"error": "Please type a question."})
        if len(question) > MAX_DEMO_CHARS:
            return self._send(400, {"error": f"Please keep questions under {MAX_DEMO_CHARS} characters."})

        try:
            limited = _within_limits(_visitor_id(self.headers))
            if limited:
                return self._send(429, {"error": limited})
            return self._send(200, ask(question))
        except AssistantUnavailable as exc:
            return self._send(503, {"error": str(exc)})
        except Exception:  # noqa: BLE001
            return self._send(503, {"error": "The IT assistant is temporarily unavailable. Please try again shortly."})
