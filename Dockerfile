# Use NVIDIA CUDA base image for GPU support
# FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04
FROM pytorch/pytorch:2.7.0-cuda11.8-cudnn9-runtime
# Set environment variables
# ENV PYTHONUNBUFFERED=1 \
#     DEBIAN_FRONTEND=noninteractive \
#     TRANSFORMERS_CACHE=/app/.cache/huggingface \
#     HF_HOME=/app/.cache/huggingface \
#     TORCH_HOME=/app/.cache/torch

# # Install system dependencies
# RUN apt-get update && apt-get install -y \
#     python3.11 \
#     python3-pip \
#     git \
#     wget \
#     && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install -r requirements.txt

# RUN pip install --no-cache-dir torch==2.7.1+cu118 torchvision==0.22.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

# Download NLTK data
RUN python3 -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# Copy application code
COPY config.py .
COPY app.py .
COPY local_test.py .
COPY rag/ ./rag/
COPY utils/ ./utils/
COPY data/ ./data/

# Create necessary directories
RUN mkdir -p /app/data/documents /app/data/index /app/.cache/huggingface

# Expose port
EXPOSE 5010

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5010/ || exit 1

# Run with gunicorn for production
CMD ["gunicorn", "app:app", \
     "--workers", "1", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:5010", \
     "--timeout", "300", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "--log-level", "info"]