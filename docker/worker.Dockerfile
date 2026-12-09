# Evaluation worker: sends the images to a submission's API, checks and scores
# the answers (kvrel evaluate / validate / score). No GPU, no model; the same
# image runs the participants' local test and the organizers' evaluation.
# Build from the repo root:  docker build -f docker/worker.Dockerfile .
FROM python:3.12-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/kvrel
COPY docker/constraints.txt /tmp/constraints.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -c /tmp/constraints.txt . && kvrel --help > /dev/null
COPY docker/worker.sh /usr/local/bin/kvrel-worker
RUN chmod 755 /usr/local/bin/kvrel-worker

ENTRYPOINT ["kvrel-worker"]
