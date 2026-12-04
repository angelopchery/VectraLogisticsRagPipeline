from vectra_rag import config
from vectra_rag.guardrails import enforce_escalations, validate
from vectra_rag.kb import load_kb

KB = {a["doc_id"]: {"doc_id": a["doc_id"], "status": a["status"], "content": a["body"]} for a in load_kb()}


def lookup(ids):
    return [KB[i] for i in ids if KB[i]["status"] == "current"]


EVIDENCE = [KB["KB-007"], KB["KB-006"]]


def test_citations_outside_evidence_are_dropped():
    raw = {"answer": "Use zt-gw.", "citations": ["KB-007", "KB-099"], "abstained": False}
    result, outcome, notes = validate(raw, EVIDENCE, lookup)
    assert result["citations"] == ["KB-007"] and notes["dropped_citations"] == ["KB-099"]


def test_no_valid_citation_fails_closed():
    result, outcome, _ = validate({"answer": "Something", "citations": [], "abstained": False}, EVIDENCE, lookup)
    assert result["abstained"] is True and outcome == "no valid citation, failed closed"


def test_abstention_uses_fixed_ticket_message():
    result, _, _ = validate({"answer": "Not covered", "citations": ["KB-007"], "abstained": True}, EVIDENCE, lookup)
    assert result == {"answer": config.TICKET_MESSAGE, "citations": [], "abstained": True}


def test_p1_answer_gets_the_phone_rule_from_kb003():
    text, cites, added = enforce_escalations("Raise it as a P1 ticket.", ["KB-005"], [KB["KB-005"]], lookup)
    assert "ext. 4357" in text and cites == ["KB-005", "KB-003"] and added == ["P1 must be phoned in"]


def test_p1_answer_that_already_has_the_extension_is_unchanged():
    text = "Raise a P1 ticket and phone ext. 4357."
    assert enforce_escalations(text, ["KB-005", "KB-003"], [KB["KB-005"], KB["KB-003"]], lookup) == \
        (text, ["KB-005", "KB-003"], [])


def test_security_answer_gets_secops_extension():
    text, cites, added = enforce_escalations("Disconnect from the network and tell SecOps.", ["KB-006"], [KB["KB-006"]], lookup)
    assert "ext. 7333" in text and added == ["security incidents go to SecOps"]


def test_unrelated_answer_is_untouched():
    text = "Never disable antivirus or endpoint protection."
    assert enforce_escalations(text, ["KB-006"], [KB["KB-006"]], lookup) == (text, ["KB-006"], [])
