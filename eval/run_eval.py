"""离线评测 CLI（可验证性闸口）：

    python -m eval.run_eval [--k 5] [--min-recall 0.8]
                            [--save eval/report.json]
                            [--baseline eval/baseline.json]

对 dataset 里可回答问题跑混合检索，算 recall@k / MRR；对知识库外问题验证是否被拒答。
需要先建库（scripts.build_index）。检索部分零 LLM，可进 CI。

两道关卡：
  1) 绝对门槛：recall@k ≥ --min-recall 且 库外误答率 ≤ --max-refuse-error（原有）。
  2) 回归闸门（--baseline 提供时）：和钉死的基线比，任一项退化超容差即 FAIL——
     这样"改了分块/检索参数/阈值会不会偷偷变差"不再靠肉眼看，而是 CI 里可跑的断言。
"""

import argparse
import json
import sys
import time

from agents.guardrails import should_refuse
from eval.dataset import ANSWERABLE, UNANSWERABLE
from eval.metrics import regression_check, summarize
from rag.retriever import retrieve


def _hit_and_rank(question: str, law: str, article: str, k: int):
    result = retrieve(question)
    chunks = result["chunks"]
    ranks = [i for i, c in enumerate(chunks, 1) if c["law"] == law and c["article"] == article]
    rank = ranks[0] if ranks else None
    hit = rank is not None and rank <= k
    return hit, rank, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--min-recall", type=float, default=0.8)
    ap.add_argument("--max-refuse-error", type=float, default=0.2, help="知识库外问题被误答的比例上限")
    ap.add_argument("--save", default="", help="把完整评测结果写成 JSON 到该路径")
    ap.add_argument("--baseline", default="", help="对比的基线 JSON；任一项退化超容差则 FAIL")
    args = ap.parse_args()

    t0 = time.perf_counter()
    hits, ranks, per_query = [], [], []
    for item in ANSWERABLE:
        hit, rank, res = _hit_and_rank(item["question"], item["law"], item["article"], args.k)
        hits.append(hit)
        ranks.append(rank)
        per_query.append({"question": item["question"], "law": item["law"], "article": item["article"],
                          "hit": hit, "rank": rank, "confidence": round(res["confidence"], 4)})
        mark = "✅" if hit else "❌"
        print(f"{mark} recall: {item['question'][:20]} → 期望 {item['article']} 名次={rank} 置信={res['confidence']:.2f}")

    metrics = summarize(hits, ranks, args.k)
    print("\n检索指标:", metrics)

    refuse_err, unans_rows = 0, []
    for item in UNANSWERABLE:
        res = retrieve(item["question"])
        refuse, _ = should_refuse(res)
        unans_rows.append({"question": item["question"], "confidence": round(res["confidence"], 4), "refused": refuse})
        if not refuse:
            refuse_err += 1
            print(f"⚠️ 误答(应拒答): {item['question'][:20]} 置信={res['confidence']:.2f}")
    refuse_rate = refuse_err / (len(UNANSWERABLE) or 1)
    print(f"\n知识库外误答率: {refuse_rate:.2f}")

    current = {**metrics, "refuse_error_rate": round(refuse_rate, 3)}
    gate = metrics["recall@k"] >= args.min_recall and refuse_rate <= args.max_refuse_error
    print("\n绝对门槛:", "PASS" if gate else "FAIL")

    baseline_res = None
    if args.baseline:
        try:
            with open(args.baseline, encoding="utf-8") as f:
                baseline = json.load(f)
        except FileNotFoundError:
            print(f"\n❌ 基线文件不存在：{args.baseline}（先跑一次 --save 并另存为 baseline）")
            sys.exit(2)
        baseline_res = regression_check(current, baseline.get("metrics", baseline))
        flag = "PASS" if baseline_res["ok"] else "FAIL"
        print(f"回归闸门 vs {args.baseline}: {flag}")
        for v in baseline_res["violations"]:
            print(f"  ⚠️ 退化 {v['metric']}: 基线 {v['baseline']} → 本次 {v['current']} "
                  f"(Δ{v['delta']:+}，容差 {v['tol']})")

    if args.save:
        report = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                  "k": args.k, "params": {"min_recall": args.min_recall,
                                          "max_refuse_error": args.max_refuse_error},
                  "metrics": current, "answerable": per_query, "unanswerable": unans_rows}
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n报告已存 → {args.save}")

    ok = gate and (baseline_res["ok"] if baseline_res is not None else True)
    print("\n结果:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
