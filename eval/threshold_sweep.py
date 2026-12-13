"""拒答阈值扫描：python -m eval.threshold_sweep [--save eval/threshold_report.json]

兑现 README / guardrails 里那句"阈值 0.55 是评测集扫定的"——把它真的扫出来：
对每个评测问题跑混合检索，取 retrieve() 返回的"置信度"（= guardrails 用来判拒答的信号：
启用 rerank 时为最高 cross-encoder rerank 分，否则回退最高向量余弦相似度），分成「应可答」
和「库外应拒答」两堆，看它们的分布能不能干净切开、最优切点在哪。

零 LLM、纯离线，只需先建库。产出的 JSON 报告可当"这个阈值不是拍脑袋"的证据留档。
报告里同时记录本次置信度来源（rerank 是否启用），方便后续语料/模型变更后对照。
"""

import argparse
import json
import sys
import time

from core.config import settings
from eval.dataset import ANSWERABLE, UNANSWERABLE
from eval.metrics import recommend_threshold
from rag.reranker import is_active as reranker_active
from rag.retriever import retrieve


def _collect():
    """跑全部评测问题，返回 (samples[(置信,是否应可答)], 明细行)。"""
    samples, rows = [], []
    for item in ANSWERABLE:
        conf = retrieve(item["question"])["confidence"]
        samples.append((conf, True))
        rows.append({"kind": "answerable", "question": item["question"], "confidence": round(conf, 4)})
    for item in UNANSWERABLE:
        conf = retrieve(item["question"])["confidence"]
        samples.append((conf, False))
        rows.append({"kind": "unanswerable", "question": item["question"], "confidence": round(conf, 4)})
    return samples, rows


def _dist(vals):
    vals = sorted(vals)
    if not vals:
        return "（空）"
    mid = vals[len(vals) // 2]
    return f"n={len(vals)}  min={vals[0]:.3f} 中位={mid:.3f} max={vals[-1]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="", help="把报告写成 JSON 到该路径")
    ap.add_argument("--max-false-answer", type=float, default=0.0,
                    help="允许被误放行（该拒却答）的库外问题数量上限，默认 0")
    ap.add_argument("--max-false-refuse-rate", type=float, default=0.1,
                    help="允许被误拒的可答问题比例上限，默认 0.1")
    args = ap.parse_args()

    rerank_on = reranker_active()
    conf_src = "最高 cross-encoder rerank 分" if rerank_on else "向量余弦（rerank 未启用，降级）"

    t0 = time.perf_counter()
    samples, rows = _collect()
    ans = [s for s, label in samples if label]
    out = [s for s, label in samples if not label]
    rec = recommend_threshold(samples)

    print(f"拒答阈值扫描（置信度来源：{conf_src}）\n")
    print(f"  应可答  置信分布：{_dist(ans)}")
    print(f"  库外问题 置信分布：{_dist(out)}")
    print(f"  类间间隔 gap = 可答最低 {min(ans):.3f} - 库外最高 {max(out):.3f} = {rec['gap']:+.3f}"
          f"  → {'可干净切开（零错分阈值存在）' if rec['separable'] else '交叠（无完美切点，只能尽量少错）'}")
    print(f"\n  最优切点：threshold={rec['threshold']}  TPR={rec['tpr']}  FPR={rec['fpr']}  "
          f"accuracy={rec['accuracy']}  margin={rec['margin']}")
    cur = settings.refuse_min_score
    print(f"  当前配置 REFUSE_MIN_SCORE={cur}")

    # 用当前配置阈值评估它自己错分多少，量化"定得好不好"
    fn = sum(1 for s in ans if s < cur)          # 可答却被拒（误拒）
    fp = sum(1 for s in out if s >= cur)         # 库外却放行（误答）
    print(f"  @当前阈值：误拒可答 {fn}/{len(ans)}，库外误答 {fp}/{len(out)}")
    zero_fp_band_lo = round(max(out) + 0.005, 3)  # 略高于库外天花板，避开边界抖动
    print(f"  零库外误答带：阈值 ≥ {zero_fp_band_lo}（库外最高 {max(out):.3f}）可让库外误答=0；"
          f"再往上直到被牺牲的可答分 {min(s for s in ans if s < rec['threshold']) if fn else '—'} 之前不误拒")

    fa_ok = fp <= args.max_false_answer
    fr_ok = (fn / (len(ans) or 1)) <= args.max_false_refuse_rate
    ok = fa_ok and fr_ok

    if args.save:
        report = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "embedding_model": settings.embedding_model,
            "rerank_active": rerank_on,
            "confidence_source": conf_src,
            "current_refuse_min_score": cur,
            "recommend": rec,
            "answerable_min": round(min(ans), 4),
            "unanswerable_max": round(max(out), 4),
            "false_refuse_at_current": fn,
            "false_answer_at_current": fp,
            "budget": {"max_false_answer": args.max_false_answer,
                       "max_false_refuse_rate": args.max_false_refuse_rate},
            "sentinel_pass": ok,
            "rows": rows,
        }
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n报告已存 → {args.save}")

    # 哨兵退出码：当前阈值把"库外误答"和"可答误拒"都压在预算内则 0，否则 1。
    print(f"\n哨兵：库外误答 {fp}≤{args.max_false_answer:g} {'✓' if fa_ok else '✗'} · "
          f"误拒率 {fn}/{len(ans)}={fn/(len(ans) or 1):.3f}≤{args.max_false_refuse_rate:g} "
          f"{'✓' if fr_ok else '✗'}  → 阈值{'站得住' if ok else '需调整'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
