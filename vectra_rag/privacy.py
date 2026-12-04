"""Masking personal data before anything leaves the machine (embedding call, chat call, logs)."""
import re

PII_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    # Indian mobile: optional +91, then 10 digits starting 6-9, spaces or dashes allowed
    "PHONE": re.compile(r"(?<![\w+])(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"),
    # Employee ID format from KB-001 (VX#####)
    "EMPLOYEE_ID": re.compile(r"\bVX\d{5}\b", re.IGNORECASE),
}
# A capitalised name right after a self-introduction
NAME_INTRO = re.compile(r"\b((?i:i am|i['’]m|my name is|this is))\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})")


def redact(text: str) -> tuple[str, list[str]]:
    """Return the text with personal data replaced by typed placeholders, plus the types found."""
    found = []

    def placeholder(label):
        def _replace(_match):
            found.append(label)
            return f"[{label}]"
        return _replace

    for label, pattern in PII_PATTERNS.items():
        text = pattern.sub(placeholder(label), text)

    def _name(match):
        found.append("NAME")
        return f"{match.group(1)} [NAME]"

    text = NAME_INTRO.sub(_name, text)
    return text, sorted(set(found))
