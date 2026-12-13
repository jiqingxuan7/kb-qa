"""零 LLM 成本的检索层冒烟测试：用 eval/smoke_questions.json 验证检索命中 / 拒答。

用法：
    python scripts/smoke_test.py                 # 默认 top-k=4
    python scripts/smoke_test.py --topk 5        # 关注前 5 条
    python scripts/smoke_test.py --only answerable   # 只测可答
    python scripts/smoke_test.py --only unanswerable

只验证检索层（向量+BM25+RRF+置信度阈值），不调用大模型，秒级出结果。
答案级忠实度 / 引用正确性需另跑有 LLM 的评测。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.guardrails import should_refuse
from core.config import settings
from rag.retriever import retrieve


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_answerable(item, topk):
    r = retrieve(item["question"])
    chunks = r["chunks"][:topk]
    hit = any(c["law"] == item["law"] and c["article"] == item["article"] for c in chunks)
    rank = next(
        (i + 1 for i, c in enumerate(chunks) if c["law"] == item["law"] and c["article"] == item["article"]),
        None,
    )
    return hit, rank, r["confidence"], r["note"]


def check_unanswerable(item):
    r = retrieve(item["question"])
    refuse, reason = should_refuse(r)
    return refuse, reason, r["confidence"], r["note"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval/smoke_questions.json")
    ap.add_argument("--topk", type=int, default=settings.final_top_k)
    ap.add_argument("--only", choices=["answerable", "unanswerable"], default=None)
    args = ap.parse_args()

    data = load(args.file)
    print(f"阈值 refuse_min_score={settings.refuse_min_score}  topk={args.topk}\n")

    a_fail = 0
    if args.only in (None, "answerable"):
        print("=== 可答（应命中标注条款）===")
        for it in data["answerable"]:
            hit, rank, conf, note = check_answerable(it, args.topk)
            tag = "PASS" if hit else "FAIL"
            if not hit:
                a_fail += 1
            print(f"  [{tag}] conf={conf:.3f} rank={rank} {it['type']:9} {it['law']}{it['article']}  {it['question'][:24]}")
        print()

    u_fail = 0
    if args.only in (None, "unanswerable"):
        print("=== 库外（应被拒答）===")
        for it in data["unanswerable"]:
            refuse, reason, conf, note = check_unanswerable(it)
            tag = "PASS" if refuse else "FAIL"
            if not refuse:
                u_fail += 1
            print(f"  [{tag}] conf={conf:.3f} refuse={refuse}  {it['question'][:26]}")
        print()

    if args.only in (None, "boundary") and data.get("boundary_probes"):
        print("=== 边界探针（预期异常，不计入通过率，用于演示阈值/语义敏感性）===")
        for it in data["boundary_probes"]:
            r = retrieve(it["question"])
            refuse, _ = should_refuse(r)
            hit = any(c["law"] == it.get("law") and c["article"] == it.get("article") for c in r["chunks"][:args.topk])
            print(f"  [探针] conf={r['confidence']:.3f} refused={refuse} hit_expected={hit} expect={it['expect']}")
            print(f"         {it['question'][:30]}")
            print(f"         说明: {it['note']}")
        print()

    total = (len(data["answerable"]) if args.only != "unanswerable" else 0) + \
            (len(data["unanswerable"]) if args.only != "answerable" else 0)
    fails = a_fail + u_fail
    print(f"结果（不含边界探针）：{total - fails}/{total} 通过，{fails} 失败")
    if fails:
        print("提示：FAIL 的可答题多为检索未命中标注条款（可放宽 topk 或检查切块）；FAIL 的库外题说明置信度越过阈值，需复核 refuse_min_score。")


if __name__ == "__main__":
    main()
