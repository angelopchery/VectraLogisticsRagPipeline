"""Checks applied in code to every model output before anyone sees it.

The prompt asks the model to behave; these checks guarantee the parts that must not depend on the model:
citations must be current articles from this request's evidence, an answer without a valid citation
becomes an abstention, and mandatory escalation steps are always present.
"""
import re
from dataclasses import dataclass

from . import config
from .privacy import redact
from .retrieval import fetch_current


def abstention() -> dict:
    return {"answer": config.TICKET_MESSAGE, "citations": [], "abstained": True}


# ---------------------------------------------------------------- escalation guarantee

@dataclass(frozen=True)
class EscalationRule:
    """If an answer matches `trigger`, it must contain the phone extension stated in `source_doc`.

    The sentence that gets added is read from the source article at runtime, so if the article
    changes (a new extension, say), the guarantee follows the KB without a code change.
    """
    name: str
    source_doc: str
    trigger: re.Pattern
    rule_line: re.Pattern  # finds the sentence in the source article that states the requirement


ESCALATION_RULES = [
    EscalationRule(
        name="P1 must be phoned in",
        source_doc="KB-003",
        trigger=re.compile(r"\bP1\b"),
        rule_line=re.compile(r"^.*\bP1\b.*\bext\.\s*\d+.*$", re.M),
    ),
    EscalationRule(
        name="security incidents go to SecOps",
        source_doc="KB-006",
        trigger=re.compile(r"\bSecOps\b|security incident|ransom|disconnect from the network", re.I),
        rule_line=re.compile(r"^.*\bSecOps\b.*\bext\.\s*\d+.*$", re.M),
    ),
]
EXTENSION = re.compile(r"\bext\.\s*(\d+)")


def _clean_line(line: str) -> str:
    line = re.sub(r"^\s*(?:\d+\.|[-*])\s+", "", line)  # list markers
    return line.replace("**", "").strip()


def enforce_escalations(text: str, citations: list[str], evidence: list[dict], lookup=fetch_current):
    """Return (text, citations, names of rules that had to add their sentence)."""
    added = []
    for rule in ESCALATION_RULES:
        if not rule.trigger.search(text):
            continue
        source = next((e for e in evidence if e["doc_id"] == rule.source_doc and e["status"] == "current"), None)
        if source is None:
            source = next(iter(lookup([rule.source_doc])), None)
        if source is None:  # the rule's article is not current any more: nothing to enforce
            continue
        line_match = rule.rule_line.search(source["content"])
        ext_match = EXTENSION.search(line_match.group(0)) if line_match else None
        if not ext_match:
            continue
        if not re.search(rf"\b{ext_match.group(1)}\b", text):
            text = f"{text.rstrip()} {_clean_line(line_match.group(0))}"
            added.append(rule.name)
        if rule.source_doc not in citations:
            citations = citations + [rule.source_doc]
    return text, citations, added


# ---------------------------------------------------------------- validation

def validate(raw: dict, evidence: list[dict], lookup=fetch_current) -> tuple[dict, str, dict]:
    """Return (result, outcome, notes) for a raw model output."""
    eligible = {e["doc_id"] for e in evidence if e["status"] == "current"}
    proposed = raw.get("citations") or []
    cited = list(dict.fromkeys(c for c in proposed if c in eligible))
    notes = {"dropped_citations": sorted(set(proposed) - set(cited)), "escalations_added": []}
    text = (raw.get("answer") or "").strip()

    if raw.get("abstained"):
        return abstention(), "model abstained", notes
    if not cited or not text:
        return abstention(), "no valid citation, failed closed", notes

    text, cited, notes["escalations_added"] = enforce_escalations(text, cited, evidence, lookup)
    text, _ = redact(text)  # cheap safety net in case personal data ever slips through
    return {"answer": text, "citations": cited, "abstained": False}, "answered", notes
