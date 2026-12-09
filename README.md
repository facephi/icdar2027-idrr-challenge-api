# kvrel — key:value relation baseline

Reference baseline for the competition on **key:value relations between text
blocks** on identity documents: find the text blocks on a document image (one
line, one role, one field) and join label blocks to value blocks.

This repository has three parts:

| folder | what | for |
|---|---|---|
| `template/` | the submission template: a small web API with a placeholder model | participants: start here |
| `src/kvrel/` | the baseline: OCR, block builder, relation model, training, the official scorer, format check, evaluation client | participants: reuse, retrain, score your own data |
| repo root `Dockerfile` | the baseline packaged as an example submission (the template's API around `kvrel`) | participants: a complete working entry |

> Status: everything is in place, including the trained relation model
> (`relation_model/`), so the baseline image works as built. "Reproducing the
> baseline" has the recipe that trained it and its reference score on a
> pseudo-test set.

## How submissions are evaluated

A submission is a Docker image that serves the competition API:

* `GET /ping/` answers `{}` once the models are loaded;
* `POST /evaluate/` takes one document image (multipart field `sample`) and
  answers its blocks and relations in the competition format (below).

The test set is sequestered: the organizers start your image on their side with
one GPU partition and **no network**, send it the test images, score the answers
with the official scorer and publish the overall results after the competition
ends, when the test set is released too. There is no feedback before then: 
evaluate on held-out training data or on your own
annotated data (`kvrel score`; `kvrel train` already holds whole templates out
in its cross-validation). The local test in `template/` runs the evaluation
loop on images you have.

Limits: one GPU partition with 40 GB, 32 GB of system memory, a 20 GB
image on disk, and 10 s per document on average plus 10 min for start-up. The
evaluation machine (GPU, NVIDIA driver, CPU, shared memory) is described in
`template/README.md`.

### No network at run time

**Any** connection attempt counts against the submission, even one that fails.
Everything the container needs must be inside the image:

- **Download every model and weight file at build time** (in the Dockerfile),
  never on first use. Many libraries fetch weights lazily (Hugging Face hub,
  `torch.hub`, most OCR toolkits).
- **Switch off telemetry and update checks**: `HF_HUB_OFFLINE=1`,
  `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`,
  `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` (the template sets them).
- **Never install packages at run time.**
- **Run the local test** (`template/test_docker_image.sh`): it runs your image on
  a network with no internet. A container that keeps retrying a download shows
  up as a long start-up; look for "connection", "timed out" or "offline" in the
  logs.

See `template/README.md` for the step-by-step: put your model in
`api/predictor.py`, test, package with `prepare_submission.sh`, and send
the download link by email.

## Install

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip
.venv/bin/pytest -q                    # Windows: .venv\Scripts\pytest
```

The core (scorer, format check, converter, block builder, evaluation client)
needs no GPU; extras: `model` (XGBoost, for the relation model), `ocr` (vLLM,
GPU), `serve` (the API).

## The baseline as an example submission

Needs Docker with the NVIDIA Container Toolkit on a GPU machine. From the repo
root, with a few annotated images in `samples/` (see `samples/README.md`):

```bash
GPU_ID=0 ./test_docker_image.sh                  # build, run with no internet, check, score
./prepare_submission.sh kvrel baseline v1        # -> kvrel_baseline_v1.tgz
```

The image serves the same API as the template, with `kvrel serve` behind it:
dots.ocr reads the image, the block builder cuts its output into blocks, the
relation model joins them. Requests that arrive together are read by dots.ocr
as one batch. `GPU_ID` takes a GPU index (default 0). The API log has one line
per batch (size, queue wait, OCR time on the GPU, blocks+relations time on the
CPU, tokens generated, documents cut at the token limit) and says at start-up
whether the relation model loaded ("blocks only" means it did not: R is then 0).

**Smaller GPUs.** vLLM reserves a fixed share of the GPU's memory, 80% by
default (32 GB of the evaluation's 40 GB). Within that share the baseline needs
7.9 GiB (measured: 5.7 GiB of dots.ocr weights, 2.2 GiB of working memory)
plus the cache of one document (0.2 GiB); the rest only lets more documents run
at once. That is a 12 GB GPU at the default share; on a smaller one raise the
share, e.g. to 0.90 for 10 GB (CUDA graphs take another 0.5 GiB outside it):

```bash
KVREL_GPU_MEMORY_UTILIZATION=0.9 GPU_ID=0 ./test_docker_image.sh
```

and the same with `docker run -e KVREL_GPU_MEMORY_UTILIZATION=0.9 ...` (or the
`--gpu-memory-utilization` option of `kvrel ocr`) for the commands below. A
smaller share means fewer documents at once, so timings are slower than on the
evaluation machine. vLLM stops at start-up if the share is more than the GPU
has free (another program, e.g. a desktop, may hold some).

The image is a slim build for the 20 GB disk limit (16.6 GB, of which the
dots.ocr weights are 6.1 GB): vLLM 0.11.0 installed with pip on
`python:3.12-slim`, pinned to the package versions of the official
`vllm/vllm-openai:v0.11.0` image (`docker/constraints.txt`); the wheels carry
their own CUDA runtime and the driver comes from the host. It adds a C compiler
for the kernels vLLM compiles at start-up and leaves out FlashInfer, which can
fetch kernels from the network on first use. `docker/Dockerfile.vllm-official`
builds the same on the official image (~32 GB) as a fallback. To pin the
weights, pass a commit sha of the Hugging Face repo with
`--build-arg DOTS_REVISION=<sha>`; the image records the sha it got in
`/models/DotsOCR/REVISION`. It runs as a regular user and needs no more than
Docker's default 64 MB of shared memory.

Images are downscaled so image tokens, prompt and output fit vLLM's context
(8192 tokens with a 4096-token output cap: about 2.8 MP, ample for an ID card).

## OCR step (GPU)

The baseline reads text with the public [dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr)
model (MIT) through vLLM's offline API, one layout+text pass per image. To OCR a
folder (for training, or to inspect the output), use the baseline image:

```bash
mkdir -p ocr_out
docker run --rm --gpus '"device=0"' --network none \
  --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint kvrel \
  -v /path/to/images:/data/images:ro -v "$PWD/ocr_out:/data/ocr" kvrel-baseline \
  ocr --recursive --images /data/images --out /data/ocr --model-dir /models/DotsOCR
```

`--user` makes the output files yours rather than the image's user's (`HOME=/tmp`
gives that user a writable home for the model caches). Create output folders
before mounting them: a folder docker creates for a mount belongs to root, and the
container cannot write to it. `--only-with-gt GT` reads
only the images that have a ground-truth file in `GT` (same layout, see the
training section), e.g. to OCR just the annotated part of an image folder.

or, outside Docker: `pip install -e ".[ocr]"`, download the weights to a folder
whose name has no periods (`models/DotsOCR`, not `dots.ocr`) and run
`kvrel ocr --images ... --out ... --model-dir models/DotsOCR`.

`--recursive` reads sub-folders (one per template) and mirrors them in the
output: a document is its path without the extension (`alb/positive/doc1`), so
file names may repeat across folders.
Each `ocr_out/<id>.json` holds the image size, the OCR boxes in image pixels,
the raw model output, and the tokens generated with the reason generation
stopped (`"stop"`, or `"length"` when the output hit `--max-tokens` and was cut;
the complete cells before the cut are kept). `kvrel ocr-stats --ocr ocr_out`
gives the token percentiles and the documents that hit the cap.

## Block builder

OCR boxes rarely follow the block unit (one line, one role, one field): dots.ocr
returns layout elements that may hold a label with its value, two fields on one
line, or several lines in their own order. `kvrel.blocks` re-cuts every box using
the image (ink rows and the gaps between words; every block is shrunk to its
ink) and the OCR text (a new phrase starts after `": "`, at a run of spaces, or
before a field number such as `" 10. "`). Wide gaps always cut; narrower gaps cut
only as often as the text asks, at the place that best fits the phrase widths.

To build blocks from saved OCR files (no GPU) and score them:

```bash
kvrel blocks --ocr ocr_out --images samples/images --out blocks_out
kvrel score --gt samples/gt --pred blocks_out
```

## Relation model: training and tuning

Two XGBoost classifiers score pairs of nearby blocks: *link* (a is a label, b a
value of the same relation) and *continuation* (a and b are on the same side of
the same relation, e.g. two lines of an address). Continuation edges join blocks
into groups; groups are then paired best link first, each group used once.
Features are template-agnostic: relative geometry in units of the text height,
blocks in between, alignment, character classes, punctuation cues (trailing
colon, field number) and the similarity to label texts seen in training. During
training that *lexicon* leaves out the document's own template, so the model
learns how far to trust it on an unseen template.

Training runs on the CPU, on the blocks the builder makes from the OCR output
(aligned to the ground truth), so it sees exactly what the API sees. OCR the
training images once (above, with `--recursive`), then:

```bash
kvrel train --gt idnet_gt/train --ocr ocr_train --images /path/to/train_images --out relation_model
```

or with the baseline image (no GPU needed for this step):

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint kvrel \
  -v /path/to/train_images:/data/images:ro -v "$PWD/idnet_gt/train:/data/gt:ro" \
  -v "$PWD/ocr_train:/data/ocr:ro" -v "$PWD/relation_model:/data/model" kvrel-baseline \
  train --gt /data/gt --ocr /data/ocr --images /data/images --out /data/model
```

Each ground-truth document is paired with the OCR file and the image at the same
path below their own folders (`idnet_gt/train/esp/positive/doc1.json`,
`ocr_train/esp/positive/doc1.json`, `train_images/esp/positive/doc1.png`), which
is how `idnet_gt/` and `ocr --recursive` lay them out. If
the layouts differ (a flat OCR folder), files are paired by file name, which then
has to be unique; an ambiguous pairing is an error.

Tuning is cross-validation with whole templates held out, on R: a small
XGBoost grid (`--quick` for one setting) and the two assembly thresholds. The
best setting is refit on everything and saved to `relation_model/`, which
`docker build` copies into the image. The log has one line per grid setting
with its best cross-validated R. Each setting takes about 20–30 min on
1,200 documents (400,000 candidate block pairs), so the full grid of four takes
1.5–2 h and `--quick` about 25 min. Without `--ocr`/`--images` the model trains
on the ground-truth blocks instead.

To predict from saved OCR files without the GPU:

```bash
kvrel blocks --ocr ocr_out --images samples/images --out pred --relation-model relation_model
```

## Reproducing the baseline: training set and pseudo-test

The competition test set is sequestered, so no score on it is published before
the competition ends. The baseline's reference score is measured on a
**pseudo-test set** instead: whole templates of the training set set aside,
never seen in training or tuning, just as the competition's test templates
are unseen. Every step below can be rerun to reproduce it.

**Data.** The images are the `positive/` (genuine) images of
[IDNet](https://arxiv.org/abs/2408.01690), synthetic identity documents of 10 US
states and 10 European countries, published on Zenodo in several parts (one zip
of 2–45 GB per region). The competition uses 2,000 of their images, and this script
downloads just those (a few GB; Python 3.8+, nothing to install), checking each
against its SHA-256:

```bash
python idnet_gt/fetch_images.py --out IDNet      # resumable; --templates alb,fin for some
```

The images land in one folder per region, `IDNet/<region>/positive/<name>.png`.
The ground truth (blocks and relations) is in this repository, `idnet_gt/`,
already split:

| folder | templates | documents |
|---|---|---|
| `idnet_gt/train` | 16 | 1,600 |
| `idnet_gt/pseudo_test` | 4: `alb`, `az`, `fin`, `wv` | 400 |

The four pseudo-test templates were drawn at random (fixed seed) from the
templates with about 100 documents, before any model was trained on the split;
`idnet_gt/README.md` has the details. File names repeat across regions, so a
document is its path: `idnet_gt/train/esp/positive/x.json` is the ground truth of
`IDNet/esp/positive/x.png`.

**Recipe**, with the baseline image (`docker build -t kvrel-baseline .`); `IDNET`
is the image folder (`IDNET="$PWD/IDNet"` after the download above). The model in
`relation_model/` is the output of steps 1-2; rerun them to reproduce it, or skip
to step 3 to score the shipped model:

```bash
# 1. OCR the training images (GPU, about 1 h)
mkdir -p ocr_train
docker run --rm --gpus '"device=0"' --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --entrypoint kvrel -v "$IDNET:/data/images:ro" -v "$PWD/idnet_gt:/data/gt:ro" \
  -v "$PWD/ocr_train:/data/ocr" kvrel-baseline \
  ocr --recursive --only-with-gt /data/gt/train --images /data/images --out /data/ocr \
  --model-dir /models/DotsOCR

# 2. train the relation model (CPU, 1.5-2 h)
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint kvrel \
  -v "$IDNET:/data/images:ro" -v "$PWD/idnet_gt:/data/gt:ro" -v "$PWD/ocr_train:/data/ocr:ro" \
  -v "$PWD/relation_model:/data/model" kvrel-baseline \
  train --gt /data/gt/train --ocr /data/ocr --images /data/images --out /data/model

# 3. build with the model (rebuild after step 2) and score the API on the pseudo-test set
SAMPLES_IMAGES="$IDNET" SAMPLES_GT=idnet_gt/pseudo_test ONLY_WITH_GT=1 GPU_ID=0 ./test_docker_image.sh
```

Step 3 runs the submission exactly as the evaluation does (the API with no
network, the evaluation worker, the official scorer).

**Reference score** (pseudo-test, 400 documents):

| template | R | exact_f1 | detection | reading | reading_nfc | reading_nfc_nodiac |
|---|---|---|---|---|---|---|
| `alb` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `az` | 0.48 | 0.48 | 0.80 | 0.59 | 0.59 | 0.59 |
| `fin` | 0.18 | 0.06 | 0.82 | 0.70 | 0.70 | 0.70 |
| `wv` | 0.12 | 0.12 | 0.54 | 0.32 | 0.32 | 0.32 |
| **overall** | **0.44** | **0.41** | **0.79** | **0.65** | **0.65** | **0.65** |

The model's cross-validation score on the training set (templates held out) is
R 0.46 (`relation_model/meta.json`).

To make your own split, copy `train/` and `pseudo_test/` into one folder and
choose the templates to hold out:

```bash
kvrel split-gt --gt data/gt_all --test alb,az,fin,wv --out data/my_split   # -> train/, pseudo_test/
```

## Score predictions

The official scorer; the organizers run their own copy of it.

```bash
kvrel score --gt path/to/ground_truth --pred path/to/predictions --out report.json
```

The ground truth annotates field text only. Furniture text (titles, the MRZ)
is ignored: a predicted block overlapping no ground-truth block does not count
for detection, and a predicted relation made only of such blocks does not count
for R. A relation that touches annotated text is scored whole.

Files are paired by relative path (`gt/alb/positive/x.json` with
`pred/alb/positive/x.json`), falling back to the file name for a flat prediction
folder. A missing or invalid prediction file counts as an empty prediction. The report has the overall scores, the per-template averages
and a per-document breakdown. `--public` prints only what is published: the
overall R, detection and the three reading scores, to two decimals, as published.
The console report prints four decimals; the ranking uses the unrounded R.

| metric | role | definition |
|---|---|---|
| `R` | **ranking** | relation score: IoU ≥ 0.50 block matching, sim = J(labels)·J(values), soft F1 per document, mean per template, mean over templates |
| `exact_f1` | reported with R | a relation counts only when it is reproduced exactly |
| `detection` | reported | block F1 (Hmean) under the same block matching; predicted blocks that overlap no ground-truth block are not counted |
| `reading` | reported | 1 − NED over ground-truth blocks (missed block = NED 1), raw strings: the official reading score |
| `reading_nfc` | reported, lenient | the same after Unicode NFC normalization of both strings (`é` as one character or as `e` + accent counts the same) |
| `reading_nfc_nodiac` | reported, lenient | the same after NFC and removing diacritics, strokes included (`PEÑA` = `PENA`, `й` = `и`, `Ø` = `O`, `Đ` = `D`, `ı` = `i`; `ß`, `æ` stay) |

## Evaluating an API yourself

`kvrel evaluate` is the client the evaluation worker uses: it waits for
`/ping/`, sends every image of a folder and its sub-folders (several at a time;
`--only-with-gt GT` sends only those with ground truth) and writes each answer to
`<out>/<relative path>.json`, mirroring the image folders (`alb/positive/x.png`
-> `<out>/alb/positive/x.json`), ready for `kvrel validate` and `kvrel score`:

```bash
kvrel evaluate --api http://localhost:8001 --images samples/images --out answers --timings timings.csv
kvrel validate --pred answers --input samples/images
kvrel score --gt samples/gt --pred answers
```

It logs a progress line every 5 % of the images (with an ETA) and ends with a
summary: start-up time, seconds per document, request-time percentiles and the
slowest images. `--timings` writes one row per image (start, seconds, status).
With several requests in flight a request's time includes any wait inside the
API; `--concurrency 1` measures one image at a time.

A file is invalid if it is not JSON, a block id repeats, a relation has no label
or no value, references an unlisted block, or uses the same block as both label
and value.

## File format

The answer for one document, in the competition format:

```json
{
  "blocks": [
    {"id": 1, "box": [412, 188, 236, 24], "text": "Address"},
    {"id": 2, "box": [418, 220, 160, 30]},
    {"id": 3, "box": [418, 256, 172, 30]}
  ],
  "relations": [{"labels": [1], "values": [2, 3]}]
}
```

`box` is `[x, y, width, height]` in pixels of the given image; `text` is
optional; ids may be integers or strings. Every relation needs at least one label
and one value, and may only reference listed blocks.

Ground truth uses the same layout. Its template comes from a top-level
`"template"` key or, failing that, from the sub-folder the file sits in
(`gt/<template>/<doc>.json`). Predictions are paired by relative path, falling
back to the file name, so a flat prediction folder works too.

## Licence

* Code (everything except the two items below): MIT, see `LICENSE`.
* Ground truth in `idnet_gt/train/` and `idnet_gt/pseudo_test/`: Creative Commons
  Attribution-NonCommercial 4.0 International (CC BY-NC 4.0), see
  `idnet_gt/LICENSE`.
* Trained relation model in `relation_model/`: CC BY-NC 4.0 as well, since it is
  trained on that ground truth and keeps caption texts from it.

The IDNet images are not in this repository; they are CC0 1.0, and their
portraits are subject to the terms of Generated Photos (see `idnet_gt/README.md`).
The dots.ocr weights are downloaded at build time under their own licence.
