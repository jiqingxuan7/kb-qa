"""下载评测/服务所需的本地模型，供 CI 与首次部署复现环境。

    python -m scripts.download_models            # 下载 reranker 到 data/models/
    python -m scripts.download_models --check    # 只检查是否已就绪，缺失则 exit 1

默认从 ModelScope 下载 bge-reranker-v2-m3（国内直连、无需代理）。embedding 模型
由 sentence-transformers 在首次使用时自动下载并缓存到 ~/.cache/huggingface，
无须在此处理。weights 已存在时跳过，幂等。
"""

import argparse
import os
import sys

from core.config import settings

_WEIGHTS = ("model.safetensors", "pytorch_model.bin", "model.pt")


def weights_ready(path: str) -> bool:
    return os.path.isdir(path) and any(
        os.path.exists(os.path.join(path, w)) for w in _WEIGHTS
    )


def download_reranker(target: str) -> None:
    """用 modelscope 下载 bge-reranker-v2-m3 到本地目录。"""
    try:
        from modelscope import snapshot_download
    except ImportError:
        sys.exit(
            "[download_models] 缺少 modelscope。请先 `pip install modelscope`，"
            "或手动把 bge-reranker-v2-m3 权重放到 " + target
        )
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    snapshot_download("BAAI/bge-reranker-v2-m3", local_dir=target)
    if not weights_ready(target):
        sys.exit(f"[download_models] 下载完成但未在 {target} 找到权重文件，请检查。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="仅检查权重是否就绪，缺失 exit 1")
    args = ap.parse_args()

    target = settings.reranker_model
    if not settings.rerank_enabled:
        print("[download_models] RERANK_ENABLED=false，跳过 reranker 下载。")
        return
    if weights_ready(target):
        print(f"[download_models] reranker 权重已就绪：{target}")
        return
    if args.check:
        sys.exit(f"[download_models] 缺少 reranker 权重：{target}")
    download_reranker(target)


if __name__ == "__main__":
    main()
