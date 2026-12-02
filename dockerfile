# ---- Stage 1: builder = heavy tools (PyTorch, transformers). Used once, then thrown away ----
FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false MODEL_DIR=/artifacts

WORKDIR /build
COPY requirements-build.txt .
RUN pip install --no-cache-dir -r requirements-build.txt

COPY src/export_model.py .
# Which Hugging Face model to export (override: docker build --build-arg BASE_MODEL=...)
ARG BASE_MODEL=s-nlp/roberta_toxicity_classifier
ENV BASE_MODEL=$BASE_MODEL
# Download the pretrained model, export to ONNX, quantize to INT8, write a size/latency report
RUN python export_model.py


# ---- Stage 2: runtime = the image we ship. No PyTorch, no transformers ----
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/artifacts

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/main.py .
COPY src/templates templates/
COPY --from=builder /artifacts /artifacts

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["gunicorn", "-b", "0.0.0.0:8000", "--workers", "2", "main:app"]
