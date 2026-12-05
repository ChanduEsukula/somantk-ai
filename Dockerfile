# Somantk AI — AWS-Ready Container Image (ECR / EC2 / Batch compatible)
# CPU by default; swap base image to nvidia/cuda:12.4.1-runtime-ubuntu22.04 for EC2 GPU (g5/g6).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# OpenCV headless runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install package metadata and dependencies
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

RUN pip install --upgrade pip \
    && pip install -e ".[ml,api]" \
    && pip install ultralytics scipy httpx

EXPOSE 8000

# Default entrypoint runs the single-container FastAPI web application on port 8000
ENTRYPOINT ["somantk"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
