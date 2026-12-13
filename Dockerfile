# Multi-stage: the frontend is built with Node, then served as static files by
# the same FastAPI process, so a deployment is a single container.

FROM node:20-slim AS frontend
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build


FROM python:3.12-slim AS runtime

# "local" bakes sentence-transformers (and CPU torch) into the image. "hf_api"
# leaves both out and computes embeddings on Hugging Face instead, which keeps
# the container small enough for 512 MB hosts such as Render's free tier.
# Render passes service env vars as build args, so EMBEDDING_PROVIDER set there
# selects the variant.
ARG EMBEDDING_PROVIDER=local

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf \
    EMBEDDING_PROVIDER=${EMBEDDING_PROVIDER}

WORKDIR /app

COPY requirements.txt ./
# local: CPU-only torch first, so sentence-transformers does not pull the
# multi-GB CUDA build, then bake the model in so the first request is not a
# cold download. hf_api: everything except sentence-transformers.
RUN if [ "$EMBEDDING_PROVIDER" = "local" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu \
        && pip install -r requirements.txt \
        && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"; \
    else \
        grep -v '^sentence-transformers' requirements.txt > /tmp/requirements.txt \
        && pip install -r /tmp/requirements.txt; \
    fi \
    && mkdir -p /opt/hf

COPY multimodal_rag/ ./multimodal_rag/
COPY run.py pyproject.toml ./
COPY --from=frontend /frontend/dist ./static

# Data lives under /data. On hosts without a persistent disk it is lost on
# restart; mount a volume there to keep ingested documents.
ENV INPUT_PDF_DIR=/data/pdfs \
    EXTRACTION_DIR=/data/extracted \
    VECTOR_STORE_DIR=/data/chroma \
    DOCSTORE_DIR=/data/docstore \
    API_HOST=0.0.0.0 \
    PORT=8000

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data && chown -R app:app /data /app /opt/hf
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health')"

# Hosts such as Render choose the port through $PORT.
CMD ["sh", "-c", "exec python -m uvicorn multimodal_rag.api.app:app --host 0.0.0.0 --port \"$PORT\""]
