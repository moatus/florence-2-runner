# florence-2-runner - Florence-2 vision analysis on CUDA.
# Build context: repo root.

ARG TAG=v0.1.0
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.09-py3

FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/moatus/florence-2-runner"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.title="florence-2-runner"
LABEL org.opencontainers.image.description="Livepeer Florence-2 vision runner with OpenAI-compatible and Roboflow LMM-compatible HTTP surfaces"

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    RUNNER_PORT=8080 \
    DEVICE=cuda \
    METRICS_ENABLED=false \
    MAX_QUEUE_SIZE=1 \
    MAX_IMAGE_MB=20 \
    REQUEST_TIMEOUT_SECONDS=20 \
    MODEL_CACHE_DIR=/models \
    WORK_DIR=/tmp/florence-2-runner \
    PRELOAD_MODEL_ON_STARTUP=true \
    HF_HOME=/models/huggingface \
    TRANSFORMERS_CACHE=/models/huggingface/transformers \
    TORCH_HOME=/models/torch \
    SOURCE_URL=https://github.com/moatus/florence-2-runner

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY florence-2-runner/pyproject.toml ./
COPY florence-2-runner/src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install .

COPY scripts ./scripts

RUN mkdir -p /models /tmp/florence-2-runner

VOLUME /models

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=10m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')" || exit 1

CMD ["python", "-m", "florence_2_runner"]
