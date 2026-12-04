from vectra_rag.kb import apply_governance, check_supersession, ingestion_decision, load_kb


def test_kb_decisions():
    decisions = {a["doc_id"]: a["decision"] for a in apply_governance(load_kb())}
    assert decisions.pop("KB-002") == "retired"
    assert decisions.pop("KB-099") == "quarantined"
    assert set(decisions.values()) == {"active"} and len(decisions) == 7


def test_unknown_or_missing_status_is_quarantined():
    base = {"doc_id": "KB-100", "title": "t", "effective_date": "2026-01-01"}
    assert ingestion_decision({**base, "status": "draft"})[0] == "quarantined"
    assert ingestion_decision(base)[0] == "quarantined"


def test_supersession_links_are_consistent():
    assert check_supersession(load_kb()) == [
        "KB-002 (2023-02-01) -> superseded by KB-007 (2026-04-01, current)  OK"
    ]
