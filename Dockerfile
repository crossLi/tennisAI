# tennis_vitpose 生产镜像(端口 8010)
# 姿态后端:YOLO11n-pose(RTMPose 权重缺失,mm 系依赖已裁剪,镜像更小构建更快)

# ---------- 前端构建 ----------
ARG NODE_BASE_IMAGE=public.ecr.aws/docker/library/node:20-bookworm-slim
ARG PYTHON_BASE_IMAGE=public.ecr.aws/docker/library/python:3.10-slim
FROM ${NODE_BASE_IMAGE} AS frontend-builder

WORKDIR /app/webapp

COPY webapp/package.json webapp/package-lock.json ./
RUN npm ci

COPY webapp/ ./
RUN npm run build

# ---------- 运行时 ----------
FROM ${PYTHON_BASE_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DEVICE=cpu \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    TENNIS_LOG_RETENTION_DAYS=7

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# CPU 版 torch(py3.10 轮子);requirements 里过滤掉 torch/torchvision,避免拉到 CUDA 版
COPY requirements-docker.txt ./
RUN grep -Ev '^(torch|torchvision)([<>=!~].*)?$' requirements-docker.txt > /tmp/requirements-runtime.txt \
    && pip install --upgrade pip wheel \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.1.2 torchvision==0.16.2 \
    && pip install -r /tmp/requirements-runtime.txt

# 应用代码(生产镜像不挂载代码;不含 .env,密钥经 env_file 注入)
COPY app.py ./
COPY extract_pose_features.py summarize_pose_features.py visualize_pose.py visualize_pose_video.py ./
COPY tennis_coach ./tennis_coach
COPY models/yolo11n-pose.pt ./models/yolo11n-pose.pt

COPY --from=frontend-builder /app/webapp/dist ./webapp/dist

RUN mkdir -p /app/analysis_tasks /app/logs

EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=5 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=8).status == 200 else 1)"]

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8010"]
