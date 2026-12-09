# Submission template

Your submission is a Docker image that serves a small web API. The evaluation
starts it on a machine with one GPU and **no network**, waits until it answers
`GET /ping/`, then sends it the test images one per `POST /evaluate/` request
and keeps the answers. The test set stays with the organizers; scores are
computed on their side.

```
api/main.py        the API: keep the routes and the answer format
api/predictor.py   your model: implement Predictor.run
api/requirements.txt
Dockerfile
docker-compose.yml   local test: your API + the evaluation worker, no internet
docker-compose.gpu.yml   adds a GPU to that test (GPU_ID=0)
test_docker_image.sh
prepare_submission.sh
```

## 1. Put your model in `api/predictor.py`

`Predictor.run(image)` receives one document image (RGB, uint8, `H x W x 3`) and
returns its blocks and relations in the competition format; the docstring in
`predictor.py` has the details. Load your weights in `Predictor.__init__`; the
API accepts requests only after that. Add Python packages to
`api/requirements.txt` and system packages to the `Dockerfile`.

The evaluator may send several images at once. `api/main.py` runs your
predictor one call at a time unless you remove its lock (do that only if your
predictor is thread-safe or batches requests itself; `kvrel serve` in the
baseline shows batching).

## 2. Test it as the evaluation runs it

Put some annotated images in `../samples/images` (sub-folders are fine) and
their ground truth, in the competition layout, in `../samples/gt/<template>/`
(e.g. from `../idnet_gt/pseudo_test/`), or point `SAMPLES_IMAGES` /
`SAMPLES_GT` elsewhere. A document is its path below these folders, so the
ground truth mirrors the image folders and file names may repeat across them.
Then:

```bash
./test_docker_image.sh             # your API on CPU
GPU_ID=0 ./test_docker_image.sh    # ... or with GPU 0 (see "Adding GPU support")
```

It builds your image, starts it on a network without internet, sends every
image (several at a time), checks that each answer is valid and scores them;
it logs its progress as it goes. Answers, `timings.csv` (seconds per image) and
`report.json` land in `worker_out/` (or in `WORKER_OUT`). `ONLY_WITH_GT=1` sends
only the images that have ground truth; `CONCURRENCY=1` sends one image at a
time, for per-image timings without waits.

Nothing may be downloaded when the container runs (the network is off and any
connection attempt counts against the submission): fetch weights at build time
and switch off telemetry (the Dockerfile sets the usual variables).

### Adding GPU support

The evaluation always gives your API one GPU (see below). The local test leaves
it out unless you ask, so that the template runs on any machine, laptops and
Apple silicon included. To test with your GPU:

1. **Host:** an NVIDIA driver and the NVIDIA Container Toolkit;
   `docker run --rm --gpus all ubuntu nvidia-smi` should list the GPU.
2. **Image:** GPU builds of your packages in `api/requirements.txt`. The
   PyTorch and vLLM wheels on PyPI bring their own CUDA, so the template's
   `python:3.12-slim` base works as it is. For CUDA code of your own (custom
   kernels, TensorRT), build from an `nvidia/cuda` 12.x image instead (a
   `-devel` one to compile) and install Python there. Never install a driver in
   the image.
3. **Test:** `GPU_ID=0 ./test_docker_image.sh`, with the index `nvidia-smi`
   shows (a MIG partition is `<gpu>:<partition>`, e.g. `GPU_ID=0:1`).
   `docker-compose.gpu.yml` adds that GPU to the API container.

Without `GPU_ID`, a model that needs CUDA fails at start-up in the local test;
that only means the GPU was left out.

## The evaluation machine

Build your image for this environment; the local test reproduces it except the
GPU and the CPU limit.

| | |
|---|---|
| GPU | one GPU with 40 GB of memory, NVIDIA Ampere (A100 class, compute capability 8.0) |
| NVIDIA driver | 580: runs CUDA 12.x and 13.0 libraries |
| CPU | 32 cores, x86_64: build `linux/amd64` images (on Apple silicon: `docker build --platform linux/amd64`) |
| system memory | 32 GB |
| shared memory (`/dev/shm`) | 2 GB |
| disk | the image must stay under 20 GB unpacked |
| network | none; the API is reached on port 8001 |
| time | 10 min for start-up (until `/ping/` answers), 10 s per document on average |

What this means in practice:

- **CUDA comes from your image, the driver from the host.** Bundle the CUDA
  runtime your framework needs (the PyTorch and vLLM wheels already do, or start
  from an `nvidia/cuda` base image) and do not install a driver in the image.
- **Ampere has no FP8.** Use FP16 or BF16; kernels or engines compiled ahead of
  time (TensorRT, custom CUDA) must target `sm_80`.
- **One GPU, 40 GB.** Your container sees a single device (index 0), with no
  multi-GPU or peer-to-peer. Size GPU memory for 40 GB.
- **The container runs as whatever user your image sets.** The template runs as
  a regular user with a home folder; caches (Triton, `torch.compile`) are
  written there.

### Testing on a different GPU

The local test runs on any NVIDIA GPU (`GPU_ID`); nothing checks the model. What
a different GPU means for the result:

- **Driver.** The host driver must support the CUDA version bundled in your
  image; with an older driver the API fails at start-up with a CUDA error.
- **Memory.** With less than 40 GB your model may not fit; with more, check that
  it does not rely on it. (The baseline needs a 12 GB GPU; its README says
  how to try a smaller one.)
- **Architecture.** A newer GPU (Hopper, Ada, Blackwell) passing the test does
  not prove the image runs on Ampere: FP8, or kernels built only for newer
  architectures, work locally and fail in the evaluation. An older GPU (Volta,
  Turing) has no BF16 and may not run models that need it.
- **Speed.** Timings scale with the GPU; the 10 s per document is measured on
  the evaluation machine, so keep a margin.

**No NVIDIA GPU** (e.g. Apple silicon, or a laptop): the default local test
runs your API without one, which works if it can run on CPU (the template's
placeholder does, and so may a smaller version of your model). That checks
what does not depend on the GPU: the image builds and starts with no network,
answers `/ping/`, and every answer passes the format check and is scored.
Timings on a CPU say nothing about the 10 s per document.

## 3. Package it

```bash
./prepare_submission.sh <team_name> <algorithm_name> <version>
```

builds the image, checks it against the 20 GB limit and writes
`<team_name>_<algorithm_name>_<version>.tgz`, the file you upload.

## 4. Send it

Upload the `.tgz` file to Google Drive, Dropbox, OneDrive or a similar
file-sharing service. Set the link so that anyone who has it can download the
file without signing in or requesting access. Then email the link to the
address given on the competition website, before the deadline given there. In
the email, include your team name, the name of the algorithm and its version,
and the file's SHA-256 checksum, so we can confirm that the file we download is
the one you sent:

```bash
sha256sum <file>          # Linux
shasum -a 256 <file>      # macOS
Get-FileHash <file>       # Windows (PowerShell)
```

Don't change or delete the file until the results are announced. If the link
doesn't work, or the checksum doesn't match the file we download, we will
contact you at the address you emailed from.
