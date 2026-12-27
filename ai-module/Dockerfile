FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY ai-module/requirements.txt /app/ai-module/requirements.txt
RUN pip install --no-cache-dir -r /app/ai-module/requirements.txt

COPY ai-module/dl_core /app/ai-module/dl_core
COPY ai-module/consensus /app/ai-module/consensus
COPY ai-module/zkp /app/ai-module/zkp
COPY ai-module/network /app/ai-module/network

ENV PYTHONPATH="/app/ai-module:/app/ai-module/network:/app/ai-module/network/protos"
ENV MPLCONFIGDIR="/tmp/matplotlib_cache"
ENV EZKL_REPO_PATH="/tmp/.ezkl_swarm"
ENV MONAI_LOG_LEVEL="ERROR"
ENV PYTHONUNBUFFERED="1"

WORKDIR /app/ai-module

CMD ["python3", "/app/ai-module/network/p2p_node/hospital_swarm_node.py", "--help"]
