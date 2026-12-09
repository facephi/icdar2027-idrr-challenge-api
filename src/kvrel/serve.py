"""The competition API around the baseline (the example submission).

Same interface as the participants' template (``template/api``):

* ``GET /ping/``      -> ``{}`` once the models are loaded;
* ``POST /evaluate/`` -> one document image as the multipart field ``sample``;
  the answer is the competition JSON (``blocks``, ``relations``) plus
  ``filename``.

The evaluator may send several requests at once. Requests that arrive close
together are run through dots.ocr as one batch (up to ``max_batch``), which is
what keeps a vision-language OCR model fast; the rest of the pipeline (blocks,
relations) runs per document. A document that fails anywhere gets an empty
but valid answer, never an error. Every batch logs one line: its size, how long
its documents waited in the queue, the OCR (GPU) time, the blocks+relations
(CPU) time and the tokens generated.

``kvrel serve`` loads the models first and only then starts listening, so
``/ping/`` answers exactly when the API is ready.
"""
# no "from __future__ import annotations": FastAPI must resolve the UploadFile
# annotation of the endpoint at run time
import asyncio
import io
import queue
import sys
import threading
import time
from dataclasses import dataclass

from kvrel.blocks import build_blocks, gray_of
from kvrel.io import document_to_json
from kvrel.ocr import MAX_PIXELS, _as_generation, cells_to_boxes, parse_layout, prepare_pil
from kvrel.schema import Document

EMPTY = {"blocks": [], "relations": []}


def _log(msg: str) -> None:
    print(f"[kvrel serve] {msg}", file=sys.stderr, flush=True)


@dataclass
class _Job:
    doc_id: str
    image: object                      # PIL image, RGB
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future
    queued: float                      # time.perf_counter() when it arrived


class Pipeline:
    """dots.ocr -> blocks -> relations, with requests grouped into OCR batches.

    ``engine`` maps a list of prepared images to model outputs (``DotsOcr``, or
    a stub in tests); ``relation_model`` may be None (blocks only).
    """

    def __init__(self, engine, relation_model=None, *, max_batch: int = 8,
                 max_wait: float = 0.5) -> None:
        self.engine = engine
        self.relation_model = relation_model
        self.max_batch = max_batch
        self.max_wait = max_wait
        self.max_pixels = getattr(engine, "max_pixels", MAX_PIXELS)
        self._queue: queue.Queue[_Job] = queue.Queue()
        threading.Thread(target=self._loop, name="kvrel-batcher", daemon=True).start()

    async def predict(self, image, doc_id: str) -> dict:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._queue.put(_Job(doc_id, image, loop, future, time.perf_counter()))
        return await future

    # ------------------------------------------------------------------ #
    def _loop(self) -> None:
        while True:
            batch = [self._queue.get()]
            deadline = time.monotonic() + self.max_wait
            while len(batch) < self.max_batch:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    batch.append(self._queue.get(timeout=left))
                except queue.Empty:
                    break
            for job, result in zip(batch, self._run(batch)):
                job.loop.call_soon_threadsafe(_resolve, job.future, result)

    def _run(self, batch: list[_Job]) -> list[dict]:
        t_start = time.perf_counter()
        prepared: list = []
        for job in batch:
            try:
                prepared.append(prepare_pil(job.image, self.max_pixels))
            except Exception as exc:               # unusable image: empty answer
                _log(f"{job.doc_id}: cannot prepare the image ({exc})")
                prepared.append(None)
        ok = [p for p in prepared if p is not None]
        t_ocr = time.perf_counter()
        try:
            outputs = iter(self.engine([p[0] for p in ok]) if ok else [])
        except Exception as exc:                   # keep serving: empty answers
            _log(f"OCR failed on a batch of {len(ok)}: {exc}")
            outputs = iter([""] * len(ok))
        t_post = time.perf_counter()
        results, gens = [], []
        for job, prep in zip(batch, prepared):
            if prep is None:
                results.append(dict(EMPTY))
                continue
            gen = _as_generation(next(outputs, ""))
            gens.append((job.doc_id, gen))
            try:
                _, width, height, sx, sy = prep
                boxes = cells_to_boxes(parse_layout(gen.text), sx, sy, width, height)
                blocks = build_blocks(boxes, gray_of(job.image))
                relations = (self.relation_model.predict(blocks)
                             if self.relation_model is not None else [])
                doc = Document(job.doc_id, blocks, relations, width=width, height=height)
                results.append(document_to_json(doc))
            except Exception as exc:
                _log(f"{job.doc_id}: {type(exc).__name__}: {exc}; empty answer")
                results.append(dict(EMPTY))
        t_end = time.perf_counter()
        _log(_batch_line(batch, gens, t_start, t_ocr, t_post, t_end))
        return results


def _batch_line(batch, gens, t_start, t_ocr, t_post, t_end) -> str:
    """One log line per batch: where its time went."""
    waited = max(t_start - job.queued for job in batch)
    line = (f"batch of {len(batch)}: waited up to {waited:.1f} s, "
            f"prepare {t_ocr - t_start:.2f} s, OCR {t_post - t_ocr:.2f} s, "
            f"blocks+relations {t_end - t_post:.2f} s")
    tokens = [g.tokens for _, g in gens if g.tokens is not None]
    if tokens:
        line += f"; tokens {min(tokens)}-{max(tokens)}"
    cut = [d for d, g in gens if g.finish_reason == "length"]
    if cut:
        line += f"; cut at the token limit: {', '.join(cut)}"
    return line


def _resolve(future: asyncio.Future, result: dict) -> None:
    if not future.done():
        future.set_result(result)


def create_app(pipeline: Pipeline):
    """The FastAPI app (/ping/, /evaluate/) around a ready pipeline."""
    from fastapi import FastAPI, UploadFile
    from PIL import Image

    app = FastAPI(title="kvrel baseline")

    @app.get("/ping/")
    async def ping():
        return {}

    def decode(data: bytes):
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB")

    @app.post("/evaluate/")
    async def evaluate(sample: UploadFile):
        filename = sample.filename or "document"
        doc_id = filename.rsplit(".", 1)[0]
        try:
            data = await sample.read()
            # decode off the event loop, so requests that arrive together are
            # queued together and share an OCR batch
            image = await asyncio.to_thread(decode, data)
        except Exception as exc:
            _log(f"{filename}: unreadable image ({exc}); empty answer")
            return {**EMPTY, "filename": filename}
        result = await pipeline.predict(image, doc_id)
        return {**result, "filename": filename}

    return app


def serve(model_dir: str, relation_model_dir: str | None, *, host: str = "0.0.0.0",
          port: int = 8001, max_tokens: int = 4096, max_batch: int = 8,
          max_wait: float = 0.5, gpu_memory_utilization: float = 0.80) -> None:
    """Load the models, then start listening (``/ping/`` answers once ready)."""
    import uvicorn

    from kvrel.ocr import DotsOcr

    t0 = time.perf_counter()
    # vLLM first: it starts its engine in a forked process, and a CUDA driver
    # initialised earlier in this process (xgboost can do that when it loads)
    # breaks the fork
    engine = DotsOcr(model_dir, max_tokens=max_tokens,
                     gpu_memory_utilization=gpu_memory_utilization)
    relation_model = None
    if relation_model_dir:
        from pathlib import Path

        if (Path(relation_model_dir) / "meta.json").exists():
            from kvrel.relations import RelationModel

            try:
                relation_model = RelationModel.load(relation_model_dir)
                _log(f"relation model loaded from {relation_model_dir}")
            except Exception as exc:
                _log(f"cannot load the relation model ({exc}): blocks only")
        else:
            _log(f"no relation model in {relation_model_dir}: blocks only")
    _log(f"models loaded in {time.perf_counter() - t0:.0f} s; listening on {host}:{port}")
    app = create_app(Pipeline(engine, relation_model, max_batch=max_batch,
                                  max_wait=max_wait))
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        # on a stop signal uvicorn returns here; stopping vLLM's engine now,
        # before Python exits, keeps a clean stop free of vLLM error lines
        engine.close()
        _log("stopped")
