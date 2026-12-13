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


def test_article_with_zhi_suffix_kept_intact():
    """刑法大量存在「第X条之N」增补条款：条号须完整保留，不能把「之一」漏进正文。"""
    text = (
        "第十七条　已满十四周岁不满十六周岁的人，犯故意杀人罪的，应当负刑事责任。\n"
        "第十七条之一　已满七十五周岁的人故意犯罪的，可以从轻或者减轻处罚。"
    )
    recs = chunk_legal(text, "刑法")
    articles = [r["article"] for r in recs]
    assert "第十七条" in articles
    assert "第十七条之一" in articles
    zhi = next(r for r in recs if r["article"] == "第十七条之一")
    # 旧错切会得到 article="第十七条"、text 以「第十七条　之一　已满」开头；
    # 现在条号完整、正文直接从「已满」开始。精确整串匹配即可区分两者。
    assert zhi["text"] == (
        "刑法｜第十七条之一　已满七十五周岁的人故意犯罪的，可以从轻或者减轻处罚。"
    )


def test_fallback_when_no_article_structure():
    text = "这是一段没有条号结构的说明文字。\n\n还是正文。"
    recs = chunk_legal(text, "某指引")
    assert recs and all(r["text"] for r in recs)
