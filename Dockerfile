# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Recent pip/setuptools are required for PEP 639 metadata (license = "MIT").
RUN pip install --upgrade pip "setuptools>=77" wheel

# CPU-only PyTorch wheel keeps the image small (no CUDA libraries).
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

RUN useradd --create-home --uid 10001 orchestrator
USER orchestrator

# The same image runs locally, on Hugging Face Spaces (Docker SDK) and on Render:
# platforms that inject PORT override the default.
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000')).status == 200 else 1)"

CMD ["sh", "-c", "exec uvicorn orchestrator.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
