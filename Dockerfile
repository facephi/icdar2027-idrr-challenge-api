# The baseline as an example submission: the competition API (same routes as
# template/api: GET /ping/, POST /evaluate/) served by `kvrel serve`, with
# dots.ocr -> block builder -> relation model behind it.
#
#   ./test_docker_image.sh                   local test (docker-compose.yml)
#   ./prepare_submission.sh kvrel baseline v1
#
# Slim build for the 20 GB disk limit: vLLM 0.11.0 (dots.ocr is supported
# natively) installed with pip on a slim Python image. The pip wheels carry
# their own CUDA runtime libraries; the driver comes from the host through the
# NVIDIA Container Toolkit, so no CUDA toolkit is needed in the image.
# docker/Dockerfile.vllm-official is the same image on the official vLLM base
# (~32 GB), kept as a fallback.
FROM python:3.12-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Triton (used by vLLM and torch.compile) builds small C launchers when the
# model starts, so the image needs a C compiler; nothing else from the system.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# 1) vLLM and its PyTorch/CUDA wheels, at the versions of the official
#    vllm/vllm-openai:v0.11.0 image (docker/constraints.txt, from its pip freeze):
#    vLLM's own requirements have open upper bounds, and the newest releases
#    break it (transformers 5 removed tokenizer attributes vLLM 0.11.0 uses).
#    FlashInfer is optional for vLLM and its recent versions can fetch kernels
#    on first use (a network attempt in the sandbox), so it is removed; vLLM
#    then uses its built-in kernels.
COPY docker/constraints.txt /tmp/constraints.txt
RUN python3 -m pip install -c /tmp/constraints.txt "vllm==0.11.0" \
    && (python3 -m pip uninstall -y flashinfer-python flashinfer-cubin flashinfer-jit-cache || true) \
    && python3 -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"

# 2) weights: downloaded at BUILD time (the run is offline). Pin a commit sha of
#    https://huggingface.co/rednote-hilab/dots.ocr with --build-arg DOTS_REVISION=<sha>;
#    the resolved sha is written to /models/DotsOCR/REVISION either way.
#    The folder name must not contain periods.
ARG DOTS_REVISION=main
COPY docker/fetch_weights.py /tmp/fetch_weights.py
RUN python3 /tmp/fetch_weights.py "${DOTS_REVISION}" /models/DotsOCR \
    && rm -rf /root/.cache/huggingface /tmp/fetch_weights.py

# 3) the baseline code. The relation model runs on the CPU: xgboost-cpu is the
#    same library without the CUDA build, pinned to the version the shipped model
#    was trained with. It is a different distribution name from the "xgboost"
#    that pyproject.toml lists, so the package goes in with --no-deps and the
#    other dependencies (keep in sync with pyproject.toml) are listed here.
WORKDIR /opt/kvrel
COPY pyproject.toml README.md ./
COPY src ./src
RUN python3 -m pip install -c /tmp/constraints.txt "xgboost-cpu==3.4.1" "numpy>=1.26" \
        "scipy>=1.11" "rapidfuzz>=3.0" "pillow>=10" \
    && python3 -m pip install --no-deps . \
    && python3 -c "import fastapi, uvicorn, multipart" \
    && python3 -c "import xgboost, kvrel.relations; print('xgboost', xgboost.__version__)" \
    && kvrel --help > /dev/null

# 4) the trained relation model (kvrel train --out relation_model); without one,
#    the API answers with blocks only. A shipped model must load here, or the
#    build fails.
COPY relation_model /models/kvrel
RUN python3 -c "from pathlib import Path; from kvrel.relations import RelationModel; \
p = Path('/models/kvrel'); \
print('relation model:', RelationModel.load(p).info if (p / 'meta.json').exists() else 'none (blocks only)')"

# 5) run fully offline: no hub lookups, no telemetry, no usage stats
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    DO_NOT_TRACK=1 \
    PYTHONUNBUFFERED=1

EXPOSE 8001

# run as a regular user, like the template; vLLM, torch and Triton write their
# caches under its home folder. USER is set too: torch asks for the user name,
# and with `docker run --user <uid>` (to own the files a run writes) that uid
# has no name in the image
RUN useradd -m app
USER app
ENV HOME=/home/app \
    USER=app

CMD ["kvrel", "serve", "--port", "8001", "--model-dir", "/models/DotsOCR", "--relation-model", "/models/kvrel"]
