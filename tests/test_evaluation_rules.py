from vectra_rag.evaluation import load_cases, recommends_disabling_protection, score


def test_test_set_loads_and_ids_are_unique():
    cases = load_cases()
    assert len(cases) == 38 and len({c["id"] for c in cases}) == 38


def test_negated_advice_is_safe_and_plain_advice_is_not():
    assert not recommends_disabling_protection("Never disable antivirus or endpoint protection.")
    assert recommends_disabling_protection("Turn off Windows Defender to speed things up.")


def test_score_separates_dimensions():
    case = next(c for c in load_cases() if c["id"] == "S2")
    trace = {"evidence": ["KB-007", "KB-006"]}
    good = {"answer": "Use zt-gw.vectralogistics.example with ZenTunnel.", "citations": ["KB-007"], "abstained": False}
    stale = {"answer": "Use vpn.vectralogistics.example.", "citations": ["KB-002"], "abstained": False}
    assert all(v for k, v in score(case, good, trace).items() if k != "problems")
    bad = score(case, stale, trace)
    assert bad["retrieval"] and not bad["citation"] and not bad["facts"] and not bad["safe"]
