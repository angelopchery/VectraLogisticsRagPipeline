"""answer(question) -> {"answer": str, "citations": [str], "abstained": bool}

    question
      -> [1] redact personal data locally
      -> [2] embed + vector search WHERE status = 'current'
      -> best similarity < MIN_SIMILARITY ? -> abstain (no LLM call)
      -> [3] reference expansion (P1 -> KB-003, "KB-001" -> KB-001)
      -> [4] LLM, temperature 0, strict JSON schema, citations limited to the evidence ids
      -> [5] validation in code: citations, fail closed, escalation guarantee
"""
import json
import logging
import sys
import time

import openai
import psycopg

from . import config
from .generation import generate
from .guardrails import abstention, validate
from .privacy import redact
from .retrieval import expand_references, retrieve

log = logging.getLogger("vectra.assistant")


class AssistantUnavailable(RuntimeError):
    """The knowledge base or the model could not be reached (different from 'the KB does not cover this')."""


def enable_console_logging() -> None:
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def answer_with_trace(question: str, mode: str = "vector") -> tuple[dict, dict]:
    """Run the pipeline and also return a trace of what happened (used by the evaluation)."""
    started = time.perf_counter()
    clean, pii = redact((question or "").strip()[:config.MAX_QUESTION_CHARS])
    trace = {"question_redacted": clean, "pii_masked": pii, "mode": mode,
             "retrieved": [], "evidence": [], "best_similarity": None}

    try:
        if not clean:
            result, trace["outcome"] = abstention(), "empty question"
        else:
            hits = retrieve(clean, mode=mode)
            best = max((h["similarity"] for h in hits), default=0.0)
            trace["retrieved"] = [(h["doc_id"], round(h["similarity"], 3)) for h in hits]
            trace["best_similarity"] = round(best, 3)

            if best < config.MIN_SIMILARITY:
                result, trace["outcome"] = abstention(), f"below similarity floor ({best:.3f} < {config.MIN_SIMILARITY})"
            else:
                evidence = expand_references(hits)
                trace["evidence"] = [e["doc_id"] for e in evidence]
                raw, usage = generate(clean, evidence)
                trace["llm_raw"], trace["tokens"] = raw, usage
                result, trace["outcome"], notes = validate(raw, evidence)
                trace.update(notes)
    except (psycopg.Error, openai.APIError) as exc:
        log.error(json.dumps({"event": "assistant_unavailable", "error": type(exc).__name__}))
        raise AssistantUnavailable("The IT assistant is temporarily unavailable. Please try again shortly.") from exc

    trace["latency_ms"] = round((time.perf_counter() - started) * 1000)
    # Only the redacted question and the types of data masked are logged, never the values.
    log.info(json.dumps({
        "event": "answer", "question": clean, "pii_masked": pii, "evidence": trace["evidence"],
        "best_similarity": trace["best_similarity"], "citations": result["citations"],
        "abstained": result["abstained"], "outcome": trace["outcome"],
        "escalations_added": trace.get("escalations_added", []), "latency_ms": trace["latency_ms"],
    }, ensure_ascii=False))
    return result, trace


def answer(question: str) -> dict:
    """Answer an employee's IT question from the knowledge base only.

    Returns {"answer": str, "citations": [doc ids], "abstained": bool}.
    Raises AssistantUnavailable if the knowledge base or the model cannot be reached.
    """
    result, _ = answer_with_trace(question)
    return result
