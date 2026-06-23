# App image for the LLM ensemble orchestrator.
#
# This image runs the orchestrator and local GGUF inference directly via
# llama-cpp-python. Mount model files into /app/models or configure
# LLAMACPP_*_MODEL_PATH.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    LLAMACPP_N_CTX=4096 \
    LLAMACPP_N_GPU_LAYERS=-1

WORKDIR /app

# Install deps first for better layer caching.
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY . .

# Run as a non-root user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# `python` entrypoint, so you can run any script:
#   docker run --rm <image> pipeline.py --input examples/sample_news.csv --no-require-gpu
#   docker run --rm <image> evaluate.py --show-leaderboard
ENTRYPOINT ["python"]
CMD ["pipeline.py", "--input", "examples/sample_news.csv", "--no-require-gpu"]
