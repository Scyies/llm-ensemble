# App image for the LLM ensemble orchestrator.
#
# This container only ORCHESTRATES — it reads the input table, calls llama.cpp
# servers over HTTP, votes, and writes results. It does NOT need a GPU itself.
# Run llama-server on the host so it keeps native GPU access (NVIDIA / AMD /
# Apple); the container reaches it via LLAMACPP_*_BASE_URL.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    LLAMACPP_BASE_URL=http://host.docker.internal:8080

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
