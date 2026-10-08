from agents.citation import grounding_rate, verify_citations, verify_quote


def _chunks():
    return [
        {"text": "民法典｜第五百八十五条　约定的违约金过分高于造成的损失的，可以请求适当减少。",
         "law": "民法典", "article": "第五百八十五条"},
    ]


def test_ground_when_quote_is_substring():
    res = verify_quote("违约金过分高于造成的损失的，可以请求适当减少", _chunks())
    assert res["status"] == "grounded"
    assert res["matched"]["article"] == "第五百八十五条"


def test_unverified_when_quote_not_in_chunks():
    res = verify_quote("违约金最高不超过合同总额的百分之三十", _chunks())
    assert res["status"] == "unverified"
    assert res["matched"] is None


def test_whitespace_normalized():
    res = verify_quote("违约金 过分高于\n造成的损失的", _chunks())
    assert res["status"] == "grounded"


def test_citations_filled_from_match():
    out = verify_citations([{"law": "", "article": "", "quote": "可以请求适当减少"}], _chunks())
    assert out[0]["law"] == "民法典"
    assert out[0]["article"] == "第五百八十五条"
    assert grounding_rate(out) == 1.0
