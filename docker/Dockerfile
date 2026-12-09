# Serving image for synthbench generators. Implements the SageMaker hosting contract
# (GET /ping, POST /invocations on :8080), so it runs as a real-time endpoint, serverless endpoint,
# Batch Transform job, or plain container.
#
#   docker build -f docker/Dockerfile -t synthbench-serve .
#   docker run -p 8080:8080 -v $PWD/runs/<id>/generators/diffusion:/opt/ml/model/generator:ro synthbench-serve

FROM python:3.11-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# CPU wheels keep the image ~1.5 GB smaller; sampling is inference-only and runs fine on CPU.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"

FROM python:3.11-slim
LABEL org.opencontainers.image.source="https://github.com/vishnu14377/synthetic-claims-bench"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SYNTHBENCH_LOG_FORMAT=json \
    SYNTHBENCH_MODEL_DIR=/opt/ml/model/generator
COPY --from=build /opt/venv /opt/venv
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ping')"
# SageMaker starts the container as `docker run <image> serve`.
ENTRYPOINT ["synthbench"]
CMD ["serve"]
