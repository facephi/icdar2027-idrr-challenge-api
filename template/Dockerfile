# Submission image: the competition API (api/main.py) around your predictor.
#
# Everything the container needs must be inside the image: it runs with no
# network. Put your weights under api/ (e.g. api/weights/) or download them in a
# RUN step here (the build has network); never at run time.
FROM python:3.12-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /usr/local/app

# System packages your model needs go here (apt-get install ...).

COPY api/requirements.txt ./api/requirements.txt
RUN pip install -r ./api/requirements.txt
COPY api ./api

# No downloads, telemetry or update checks at run time
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

EXPOSE 8001

# Run as a regular user; it needs a home folder for any library caches
RUN useradd -m app
USER app
ENV HOME=/home/app

CMD ["fastapi", "run", "api/main.py", "--host", "0.0.0.0", "--port", "8001"]
