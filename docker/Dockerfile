# Base: NVIDIA TF2 container (CUDA 12.3, cuDNN 9, TF 2.15)
FROM nvcr.io/nvidia/tensorflow:24.01-tf2-py3

# Environment
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TF_GPU_THREAD_MODE=gpu_private
ENV TF_GPU_THREAD_COUNT=2
ENV TF_ENABLE_ONEDNN_OPTS=0
ENV NCCL_DEBUG=WARN
ENV NCCL_IB_DISABLE=0
ENV NCCL_NET_GDR_LEVEL=2

# System deps
RUN apt-get update && apt-get install -y \
    git wget curl libgl1-mesa-glx libglib2.0-0 \
    libsm6 libxrender1 libxext6 \
    postgresql-client \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy codebase
COPY . /app
WORKDIR /app

# Entrypoint
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
