from vectra_rag.kb import chunk_article, chunk_profile, content_hash, load_kb


def test_one_chunk_per_article_and_tables_whole():
    for a in load_kb():
        chunks = chunk_article(a)
        assert len(chunks) == 1
        assert chunks[0]["content"].startswith("# ")
        if "|---" in a["body"].replace(" ", ""):
            table_lines = [l for l in a["body"].splitlines() if l.startswith("|")]
            assert all(l in chunks[0]["content"] for l in table_lines)


def test_articles_are_small():
    assert max(r["tokens"] for r in chunk_profile(load_kb())) < 500


def test_hash_changes_with_body_or_model():
    a = load_kb()[0]
    assert content_hash(a, "m1") != content_hash({**a, "body": a["body"] + "x"}, "m1")
    assert content_hash(a, "m1") != content_hash(a, "m2")
