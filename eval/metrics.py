"""检索质量指标 + 可验证性内核：recall@k、MRR、拒答阈值推荐、基线回归检查。

全部纯 Python、零网络、零依赖，可直接进 CI 当质量闸口与单测对象。沿用
resume-optimizer eval/objective.py 的思路：可量化、无需 LLM 的部分（检索命中、
阈值扫描、掉点判定）离线跑进 CI；答案忠实度等需要 LLM 的部分才放到 --live。

这里把「拒答阈值 0.55 从哪来」「这次改动有没有让检索掉点」两件过去只在 README
口头断言的事，变成两个能跑、能被单测、能对基线比函数的确定性算法。
"""


def recall_at_k(expected_hit: bool, k: int) -> float:
    """单条：期望法条是否出现在前 k 个检索结果里（1/0）。"""
    return 1.0 if expected_hit else 0.0


def reciprocal_rank(rank: int | None) -> float:
    """单条：首次命中的倒数排名；未命中为 0。rank 从 1 起。"""
    return (1.0 / rank) if rank and rank > 0 else 0.0


def summarize(hits: list[bool], ranks: list[int | None], k: int) -> dict:
    """聚合一批评测结果的 recall@k 与 MRR。"""
    n = len(hits) or 1
    recall = sum(1 for h in hits if h) / n
    mrr = sum(reciprocal_rank(r) for r in ranks) / n
    return {"n": len(hits), "k": k, "recall@k": round(recall, 3), "mrr": round(mrr, 3)}


def recommend_threshold(samples: list[tuple[float, bool]], *, coarse: float = 0.01) -> dict:
    """从 (置信度, 是否应可答) 样本里扫出最优拒答阈值，兑现"阈值是数据定的"这句话。

    判据：把阈值当分类器（置信度 >= t 判为"可答"），在所有候选切点上最大化
    Youden 指数 J = TPR - FPR（即 正确放行可答 减去 误放行库外）；J 相同则取
    两类间距（margin）更大的切点，让阈值落在分布最空的位置、对抖动更稳。

    候选切点 = 粗网格(0..1 步长 coarse) ∪ 每个样本值 ± 半格，保证能落在类间空隙。
    返回 {threshold, tpr, fpr, accuracy, margin, gap, separable, n_answerable, n_unanswerable}：
      - gap = 可答最低分 - 库外最高分；>0 说明两类存在一个零错分的干净间隔
      - separable = gap > 0（存在完美切点）；否则 best 阈值只能尽量少错
    """
    ans = sorted(s for s, label in samples if label)
    out = sorted(s for s, label in samples if not label)
    if not ans or not out:
        return {"threshold": None, "error": "样本缺少可答或库外一侧，无法定阈值",
                "n_answerable": len(ans), "n_unanswerable": len(out)}

    gap = round(ans[0] - out[-1], 4)  # 可答下沿 vs 库外上沿
    grid = [round(i * coarse, 4) for i in range(int(1 / coarse) + 1)]
    cands = set(grid)
    for v in (*ans, *out):
        cands.add(round(v + coarse / 2, 4))
        cands.add(round(v - coarse / 2, 4))
    cands = {c for c in cands if 0.0 < c < 1.0}

    best = None
    for t in sorted(cands):
        tp = sum(1 for s in ans if s >= t)
        fp = sum(1 for s in out if s >= t)
        tn = len(out) - fp
        tpr = tp / len(ans)
        fpr = fp / len(out)
        j = tpr - fpr
        # 该切点两侧留白：低于 t 的库外最高分、高于 t 的可答最低分之间的气隙
        below = max([s for s in ans if s < t], default=t)
        above = min([s for s in out if s >= t], default=t)
        margin = round((t - below) if fp == 0 else (above - t if tp == len(ans) else 0.0), 4)
        cand = {"threshold": round(t, 3), "tpr": round(tpr, 3), "fpr": round(fpr, 3),
                "accuracy": round((tp + tn) / (len(ans) + len(out)), 3),
                "margin": margin, "j": round(j, 4)}
        key = (cand["j"], cand["margin"], cand["accuracy"])
        if best is None or key > best[0]:
            best = (key, cand)

    res = best[1]
    res["gap"] = gap
    res["separable"] = gap > 0
    res["n_answerable"] = len(ans)
    res["n_unanswerable"] = len(out)
    return res


def regression_check(current: dict, baseline: dict, *,
                     recall_drop: float = 0.02, mrr_drop: float = 0.05,
                     refuse_rise: float = 0.05) -> dict:
    """把本次指标和钉死的基线对比，任一项退化超容差即判失败——这就是"防掉点"的闸。

    current/baseline 都形如 {"recall@k":…, "mrr":…, "refuse_error_rate":…}。
    只对"变差方向"报违规：recall@k / mrr 下降超阈值、库外误答率(refuse_error_rate)上升超阈值。
    基线里缺的字段跳过（向后兼容）。返回 {ok, violations:[{metric, baseline, current, delta, tol}]}。
    """
    rules = [
        ("recall@k", "min", recall_drop),      # 越大越好，降了算退化
        ("mrr", "min", mrr_drop),              # 越大越好
        ("refuse_error_rate", "max", refuse_rise),  # 越小越好，升了算退化
    ]
    violations = []
    for metric, better, tol in rules:
        if metric not in baseline or metric not in current:
            continue
        base, cur = baseline[metric], current[metric]
        if base is None or cur is None:
            continue
        delta = round(cur - base, 4)
        worse = (delta < -tol) if better == "min" else (delta > tol)
        if worse:
            violations.append({"metric": metric, "baseline": base, "current": cur,
                               "delta": delta, "tol": tol})
    return {"ok": not violations, "violations": violations}
