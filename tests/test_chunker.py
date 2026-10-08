from rag.chunker import chunk_legal


def test_splits_by_article_and_tracks_chapter():
    text = (
        "第八章　违约责任\n\n"
        "第五百七十七条　当事人一方不履行合同义务，应当承担继续履行。\n\n"
        "第五百八十五条　约定的违约金过分高于造成的损失的，可以请求适当减少。"
    )
    recs = chunk_legal(text, "民法典")
    articles = [r["article"] for r in recs]
    assert "第五百七十七条" in articles
    assert "第五百八十五条" in articles
    for r in recs:
        assert r["law"] == "民法典"
        assert r["chapter"] == "第八章　违约责任"
        assert r["id"]  # 有稳定 id


def test_ids_stable_and_unique():
    text = "第五百零一条　甲。\n\n第五百零二条　乙。"
    a = chunk_legal(text, "民法典")
    b = chunk_legal(text, "民法典")
    assert [r["id"] for r in a] == [r["id"] for r in b]  # 幂等
    assert len({r["id"] for r in a}) == 2                 # 唯一


def test_fallback_when_no_article_structure():
    text = "这是一段没有条号结构的说明文字。\n\n还是正文。"
    recs = chunk_legal(text, "某指引")
    assert recs and all(r["text"] for r in recs)
