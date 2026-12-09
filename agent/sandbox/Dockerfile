# Image for running model-written generator scripts in isolation (sandbox: docker).
# Build once:  docker build -t synapse-sandbox sandbox/
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy pandas && useradd --create-home --uid 10001 runner
USER runner
WORKDIR /out
