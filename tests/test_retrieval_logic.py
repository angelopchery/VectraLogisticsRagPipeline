from vectra_rag.retrieval import expand_references, rrf_fuse


def test_rrf_rewards_agreement_between_rankings():
    assert rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])[:2] in (["a", "b"], ["b", "a"])
    assert rrf_fuse([["a", "b"], ["b", "c"]])[0] == "b"


def fake_fetch(ids):
    return [{"doc_id": i, "title": "", "status": "current", "content": "", "similarity": None, "via": None}
            for i in sorted(ids)]


def test_p1_in_top_article_pulls_in_kb003():
    hits = [{"doc_id": "KB-005", "content": "raise it as **P1**.", "status": "current"}]
    out = expand_references(hits, fetch=fake_fetch)
    assert [h["doc_id"] for h in out] == ["KB-005", "KB-003"] and out[1]["via"] == "referenced by KB-005"


def test_named_reference_is_added_once():
    hits = [{"doc_id": "KB-006", "content": "Change your password (KB-001).", "status": "current"},
            {"doc_id": "KB-001", "content": "", "status": "current"}]
    assert len(expand_references(hits, fetch=fake_fetch)) == 2
