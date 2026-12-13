FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 系统依赖：pymupdf / sentence-transformers 的底层库在 slim 上通常需要这些
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 模型（data/models 下 2.2G 的 reranker）不进镜像，运行时用卷挂载；
# embedding 模型首次启动由 sentence-transformers 下载到 /root/.cache。
EXPOSE 8000 8501

# 默认起后端；docker-compose 里前端服务会覆盖 command。
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
