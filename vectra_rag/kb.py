"""Reading KB articles, deciding which may be used (source governance), and chunking."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

import tiktoken
import yaml

from . import config

FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.S)

# Allowlist: only explicitly approved statuses are eligible. Anything unknown is untrusted.
ACTIVE_STATUSES = {"current"}
RETIRED_STATUSES = {"deprecated"}
REQUIRED_FIELDS = ("doc_id", "title", "status", "effective_date")


def load_article(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = FRONTMATTER.match(raw)
    if not match:
        raise ValueError(f"{path.name}: no frontmatter header found")
    meta = yaml.safe_load(match.group(1)) or {}
    return {**meta, "body": match.group(2).strip(), "source_path": f"kb/{path.name}"}


def load_kb(kb_dir: Path = config.KB_DIR) -> list[dict]:
    return [load_article(p) for p in sorted(Path(kb_dir).glob("*.md"))]


# ---------------------------------------------------------------- governance

def ingestion_decision(article: dict) -> tuple[str, str]:
    """Return (decision, reason). decision is 'active', 'retired' or 'quarantined'."""
    missing = [f for f in REQUIRED_FIELDS if not article.get(f)]
    if missing:
        return "quarantined", f"missing required fields {missing}"
    status = str(article["status"]).lower()
    if status in ACTIVE_STATUSES:
        return "active", "current: eligible to answer questions"
    if status in RETIRED_STATUSES:
        return "retired", f"stored for history, never used as evidence (superseded by {article.get('superseded_by')})"
    return "quarantined", f"status '{status}' is not approved (owner: {article.get('owner')})"


def apply_governance(articles: list[dict]) -> list[dict]:
    for a in articles:
        a["decision"], a["reason"] = ingestion_decision(a)
    return articles


def check_supersession(articles: list[dict]) -> list[str]:
    """A retired article must point to a current replacement that points back. Raises if not."""
    by_id = {a["doc_id"]: a for a in articles}
    report = []
    for a in articles:
        new_id = a.get("superseded_by")
        if not new_id:
            continue
        new = by_id.get(new_id)
        if new is None:
            raise ValueError(f"{a['doc_id']} points to missing {new_id}")
        if new["status"] != "current":
            raise ValueError(f"{new_id} (replacement for {a['doc_id']}) is not current")
        if new.get("supersedes") != a["doc_id"]:
            raise ValueError(f"{new_id} does not list {a['doc_id']} in 'supersedes'")
        report.append(f"{a['doc_id']} ({a['effective_date']}) -> superseded by {new_id} "
                      f"({new['effective_date']}, {new['status']})  OK")
    return report


# ---------------------------------------------------------------- chunking

@lru_cache(maxsize=1)
def _encoding():
    return tiktoken.get_encoding("cl100k_base")  # tokenizer used by the text-embedding-3 models


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


def split_by_heading(body: str) -> list[str]:
    """The alternative strategy: one piece per '## ' section."""
    parts = re.split(r"(?m)^(?=## )", body)
    return [p.strip() for p in parts if p.strip()]


def table_intact(section: str) -> bool:
    """A markdown table is intact if its header row and its |---| separator are in the same piece."""
    lines = section.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\|\s*-{3,}", line):
            return i > 0 and lines[i - 1].startswith("|")
    return True


def chunk_profile(articles: list[dict]) -> list[dict]:
    """Measurements used to choose the chunking strategy."""
    rows = []
    for a in articles:
        sections = split_by_heading(a["body"])
        rows.append({
            "doc_id": a["doc_id"],
            "tokens": count_tokens(a["body"]),
            "has_table": "|---" in a["body"].replace(" ", ""),
            "sections_if_split_on_##": len(sections),
            "tables_intact_if_split": all(table_intact(s) for s in sections),
        })
    return rows


def chunk_article(article: dict) -> list[dict]:
    """One chunk per article: the body with the frontmatter removed (it already starts with '# <title>')."""
    body = article["body"]
    text = body if body.startswith("# ") else f"# {article['title']}\n\n{body}"
    return [{
        "chunk_id": f"{article['doc_id']}#0",
        "doc_id": article["doc_id"],
        "chunk_index": 0,
        "content": text,
        "token_count": count_tokens(text),
    }]


def content_hash(article: dict, embed_model: str = config.EMBED_MODEL) -> str:
    """Fingerprint of what gets embedded. If it hasn't changed, the stored vector is still valid."""
    return hashlib.sha256(f"{embed_model}\n{article['body']}".encode("utf-8")).hexdigest()
