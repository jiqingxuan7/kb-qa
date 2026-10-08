"""建库 CLI：python -m scripts.build_index [--corpus data/corpus] [--rebuild]"""

import argparse

from rag.ingest import build_index


def main():
    ap = argparse.ArgumentParser(description="法律知识库建库")
    ap.add_argument("--corpus", default="data/corpus", help="语料目录（.txt/.md）")
    ap.add_argument("--rebuild", action="store_true", help="先清空向量库再全量重建")
    args = ap.parse_args()
    summary = build_index(args.corpus, rebuild=args.rebuild)
    print("建库概要：", summary)


if __name__ == "__main__":
    main()
