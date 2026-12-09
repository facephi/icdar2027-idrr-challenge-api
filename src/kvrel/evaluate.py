"""The evaluation worker's client: send images to a submission's API, keep the answers.

The submission runs as a web service (see ``template/``): ``GET /ping/``
answers once it is ready, and ``POST /evaluate/`` takes one image (multipart
field ``sample``) and answers with the competition JSON. This client waits for
the service, sends every image of a folder (several at a time), and writes each
answer to ``<out>/<document_id>.json``. A request that fails or times out leaves
no file, which the scorer counts as an empty prediction.

Standard library only, so the worker image stays small.
"""
from __future__ import annotations

import csv
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kvrel.io import document_images


def _log(msg: str) -> None:
    print(f"[kvrel evaluate] {msg}", file=sys.stderr, flush=True)


def wait_until_ready(api: str, timeout: float, interval: float = 2.0) -> float | None:
    """Seconds until ``/ping/`` answered 200, or None after ``timeout``."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{api}/ping/", timeout=10) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(interval)
    return None


def _multipart(field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
            f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n')
    body = head.encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("ascii")
    return body, f"multipart/form-data; boundary={boundary}"


def send_image(api: str, path: Path, timeout: float) -> dict:
    body, ctype = _multipart("sample", path.name, path.read_bytes())
    req = urllib.request.Request(f"{api}/evaluate/", data=body, method="POST",
                                 headers={"Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


class _Progress:
    """One log line every ``every`` documents or ``interval`` seconds (whole lines:
    container logs prefix each line, so a bar redrawn in place would not show)."""

    def __init__(self, total: int, interval: float = 30.0, width: int = 20):
        self.total, self.interval, self.width = total, interval, width
        self.every = max(1, total // 20)
        self.done = self.failed = 0
        self.t0 = self.last = time.monotonic()
        self.lock = threading.Lock()

    def update(self, ok: bool) -> None:
        with self.lock:
            self.done += 1
            self.failed += not ok
            now = time.monotonic()
            if (self.done % self.every and now - self.last < self.interval
                    and self.done != self.total):
                return
            self.last = now
            elapsed = now - self.t0
            per_doc = elapsed / self.done
            fill = round(self.width * self.done / self.total)
            eta = per_doc * (self.total - self.done)
            _log(f"[{'#' * fill}{'.' * (self.width - fill)}] {self.done}/{self.total} "
                 f"({100 * self.done / self.total:.0f}%)  failed {self.failed}  "
                 f"elapsed {_duration(elapsed)}  {per_doc:.2f} s/doc  ETA {_duration(eta)}")


def _percentile(values: list[float], q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, max(0, round(q * (len(v) - 1))))]


def evaluate(api: str, images_dir: str | Path, out_dir: str | Path, *, concurrency: int = 8,
             startup_timeout: float = 600, request_timeout: float = 600,
             only_with_gt: str | Path | None = None,
             timings: str | Path | None = None) -> dict:
    """Send every image under ``images_dir`` (sub-folders included) to the API;
    answers go to ``out_dir/<document_id>.json``. With ``only_with_gt``, only the
    images that have a ground-truth file there. With ``timings``, one CSV row per
    image: when its request started (seconds after the first), how long it took
    and how it ended. With several requests in flight, a request's time includes
    any wait inside the API; ``seconds_per_document`` is the throughput."""
    api = api.rstrip("/")
    images_dir, out_dir = Path(images_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = document_images(images_dir, only_with_gt)
    paths = list(images.values())
    key_of = {p: k for k, p in images.items()}
    stats: dict = {"documents": len(paths)}
    if not paths:
        _log(f"no images in {images_dir}: nothing to send")
        return {**stats, "answered": 0, "failed": 0, "ready": False}

    _log(f"{len(paths)} images; waiting for {api}/ping/ ...")
    ready = wait_until_ready(api, startup_timeout)
    if ready is None:
        _log(f"the API did not answer /ping/ within {startup_timeout:.0f} s")
        return {**stats, "answered": 0, "failed": len(paths), "ready": False}
    stats["startup_seconds"] = round(ready, 1)
    _log(f"API ready after {_duration(ready)}; sending {len(paths)} images, "
         f"{max(1, concurrency)} at a time")

    progress = _Progress(len(paths))
    t0 = time.perf_counter()

    def one(path: Path) -> dict:
        key = key_of[path]
        start = time.perf_counter()
        status = "ok"
        try:
            answer = send_image(api, path, request_timeout)
            if isinstance(answer, dict):
                answer.pop("filename", None)
                target = out_dir / f"{key}.json"          # mirrors the image folders
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
            else:
                status = "not a JSON object"
        except urllib.error.HTTPError as exc:
            status = f"HTTP {exc.code}"
        except Exception as exc:
            status = f"{type(exc).__name__}: {exc}"
        end = time.perf_counter()
        if status != "ok":
            _log(f"{key}: {status}")
        progress.update(status == "ok")
        return {"document_id": key, "image": path.relative_to(images_dir).as_posix(),
                "start": round(start - t0, 3), "seconds": round(end - start, 3),
                "status": status}

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rows = list(pool.map(one, paths))
    seconds = time.perf_counter() - t0

    if timings is not None:
        timings = Path(timings)
        timings.parent.mkdir(parents=True, exist_ok=True)
        with timings.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: r["start"]))

    answered = [r for r in rows if r["status"] == "ok"]
    out = {**stats, "ready": True, "answered": len(answered),
           "failed": len(rows) - len(answered), "concurrency": max(1, concurrency),
           "seconds": round(seconds, 1),
           "seconds_per_document": round(seconds / len(paths), 2)}
    if answered:
        times = [r["seconds"] for r in answered]
        out["request_seconds"] = {"mean": round(sum(times) / len(times), 2),
                                  "p50": round(_percentile(times, 0.5), 2),
                                  "p90": round(_percentile(times, 0.9), 2),
                                  "max": round(max(times), 2)}
        out["slowest"] = [f"{r['image']}: {r['seconds']:.2f} s"
                          for r in sorted(answered, key=lambda r: -r["seconds"])[:5]]
    return out
