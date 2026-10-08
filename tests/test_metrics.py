from eval.metrics import reciprocal_rank, recommend_threshold, regression_check, summarize


def test_mrr_first_rank():
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(3) == 1 / 3
    assert reciprocal_rank(None) == 0.0


def test_recall_summarize():
    hits = [True, True, False]
    ranks = [1, 2, None]
    s = summarize(hits, ranks, k=3)
    assert s["recall@k"] == round(2 / 3, 3)
    assert s["mrr"] == round((1 + 0.5 + 0) / 3, 3)


def test_recommend_threshold_separable_clean_cut():
    # 可答都在 0.60~0.80，库外都在 0.30~0.48：存在零错分的干净间隔
    samples = [(0.72, True), (0.60, True), (0.80, True), (0.66, True),
               (0.30, False), (0.44, False), (0.48, False), (0.41, False)]
    r = recommend_threshold(samples)
    assert r["separable"] is True
    assert r["gap"] > 0
    assert r["tpr"] == 1.0 and r["fpr"] == 0.0  # 完美切点：全放行可答、全拦下库外
    assert 0.48 <= r["threshold"] <= 0.60        # 阈值落在两类之间的空隙


def test_recommend_threshold_overlapping_best_effort():
    # 两类交叠：没有零错分切点，应标记不可分但依旧给出最优阈值
    samples = [(0.60, True), (0.58, True), (0.57, False), (0.59, False), (0.40, False)]
    r = recommend_threshold(samples)
    assert r["separable"] is False
    assert r["gap"] < 0
    assert r["threshold"] is not None


def test_recommend_threshold_missing_side():
    r = recommend_threshold([(0.7, True), (0.6, True)])
    assert r["threshold"] is None
    assert "error" in r


def test_regression_check_within_tolerance():
    base = {"recall@k": 0.9, "mrr": 0.8, "refuse_error_rate": 0.1}
    cur = {"recall@k": 0.89, "mrr": 0.82, "refuse_error_rate": 0.12}
    assert regression_check(cur, base)["ok"] is True


def test_regression_check_catches_regression():
    base = {"recall@k": 0.9, "mrr": 0.8, "refuse_error_rate": 0.1}
    cur = {"recall@k": 0.75, "mrr": 0.8, "refuse_error_rate": 0.30}
    res = regression_check(cur, base)
    assert res["ok"] is False
    bad = {v["metric"] for v in res["violations"]}
    assert "recall@k" in bad and "refuse_error_rate" in bad
