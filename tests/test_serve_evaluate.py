"""The competition API (kvrel serve) and the worker client (kvrel evaluate),
end to end with a stub OCR engine: no GPU."""
import json
import socket
import threading
import time

import pytest

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")

from PIL import Image  # noqa: E402

from kvrel.evaluate import evaluate  # noqa: E402
from kvrel.ocr import Generation  # noqa: E402
from kvrel.scoring import score_directories, validate_directory  # noqa: E402
from kvrel.serve import Pipeline, create_app  # noqa: E402

CELL = json.dumps([{"bbox": [10, 10, 300, 60], "category": "Text",
                    "text": "Surname<br>GARCIA"}])


class StubEngine:
    """Records the batch sizes it was called with."""

    def __init__(self, fail_on: str | None = None):
        self.batches: list[int] = []
        self.lock = threading.Lock()

    def __call__(self, images):
        time.sleep(0.2)                       # long enough for requests to pile up
        with self.lock:
            self.batches.append(len(images))
        return [Generation(CELL, 20, "stop") for _ in images]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def api(request):
    engine = StubEngine()
    app = create_app(Pipeline(engine, max_batch=8, max_wait=0.1))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", engine
    server.should_exit = True
    thread.join(timeout=5)


def _images(folder, n):
    folder.mkdir()
    for k in range(n):
        Image.new("RGB", (400, 300), "white").save(folder / f"doc{k:02d}.png")
    (folder / "broken.jpg").write_bytes(b"not an image")


def test_worker_gets_a_valid_answer_for_every_image(api, tmp_path):
    url, engine = api
    images, out = tmp_path / "images", tmp_path / "answers"
    _images(images, 12)
    stats = evaluate(url, images, out, concurrency=8, startup_timeout=20)
    assert stats["ready"] and stats["answered"] == 13 and stats["failed"] == 0
    res = validate_directory(out, images)
    assert len(res["ok"]) == 13 and not res["invalid"]
    doc = json.loads((out / "doc00.json").read_text(encoding="utf-8"))
    assert "filename" not in doc                       # the worker drops it
    assert [b["text"] for b in doc["blocks"]] == ["Surname", "GARCIA"]
    assert json.loads((out / "broken.json").read_text(encoding="utf-8")) == \
        {"blocks": [], "relations": []}
    # concurrent requests were run through the OCR model together
    assert max(engine.batches) > 1 and sum(engine.batches) == 12


def test_answers_score_against_ground_truth(api, tmp_path):
    url, _ = api
    images, out, gt = tmp_path / "images", tmp_path / "answers", tmp_path / "gt" / "T"
    _images(images, 2)
    gt.mkdir(parents=True)
    for k in range(2):
        (gt / f"doc{k:02d}.json").write_text(json.dumps({
            "blocks": [{"id": 1, "box": [10, 10, 300, 30], "text": "Surname"},
                       {"id": 2, "box": [10, 40, 300, 30], "text": "GARCIA"}],
            "relations": [{"labels": [1], "values": [2]}]}), encoding="utf-8")
    evaluate(url, images, out, concurrency=2, startup_timeout=20)
    report = score_directories(tmp_path / "gt", out)
    assert report["overall"]["detection"] == 1.0      # blocks only: no relation model
    assert report["overall"]["R"] == 0.0


def test_unreachable_api_fails_fast(tmp_path):
    images = tmp_path / "images"
    _images(images, 1)
    stats = evaluate(f"http://127.0.0.1:{_free_port()}", images, tmp_path / "out",
                     startup_timeout=1)
    assert stats["ready"] is False and stats["answered"] == 0


def test_no_images_fails_without_waiting_for_the_api(tmp_path):
    (tmp_path / "images").mkdir()
    start = time.time()
    stats = evaluate(f"http://127.0.0.1:{_free_port()}", tmp_path / "images", tmp_path / "out",
                     startup_timeout=30)
    assert stats["documents"] == 0 and stats["ready"] is False
    assert time.time() - start < 5


def test_template_api_answers_a_valid_empty_prediction(tmp_path, monkeypatch):
    import io
    import sys
    from pathlib import Path

    from fastapi.testclient import TestClient

    from kvrel.io import parse_document

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "template"))
    for name in [m for m in sys.modules if m == "api" or m.startswith("api.")]:
        monkeypatch.delitem(sys.modules, name)
    from api.main import app

    client = TestClient(app)
    assert client.get("/ping/").json() == {}
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, format="PNG")
    r = client.post("/evaluate/", files={"sample": ("card.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    answer = r.json()
    assert answer.pop("filename") == "card.png"
    parse_document(answer, "card")                     # valid competition JSON


def test_images_in_sub_folders_and_only_those_with_ground_truth(api, tmp_path):
    url, _ = api
    images = tmp_path / "images"
    for country, names in (("alb", ["a1", "a2"]), ("fin", ["c1"])):
        (images / country).mkdir(parents=True)
        for n in names:
            Image.new("RGB", (400, 300), "white").save(images / country / f"{n}.png")
    gt = tmp_path / "gt" / "alb"
    gt.mkdir(parents=True)
    (gt / "a1.json").write_text(json.dumps({"blocks": [], "relations": []}), encoding="utf-8")

    stats = evaluate(url, images, tmp_path / "all", startup_timeout=20)
    assert stats["answered"] == 3
    stats = evaluate(url, images, tmp_path / "some", startup_timeout=20,
                     only_with_gt=tmp_path / "gt")
    assert stats["documents"] == 1
    assert [p.relative_to(tmp_path / "some").as_posix()
            for p in (tmp_path / "some").rglob("*.json")] == ["alb/a1.json"]
    res = validate_directory(tmp_path / "some", images, tmp_path / "gt")
    assert res["ok"] == ["alb/a1"] and not res["missing"]
    assert validate_directory(tmp_path / "some", images)["missing"] == ["alb/a2", "fin/c1"]


def test_file_names_may_repeat_across_sub_folders(api, tmp_path):
    """IDNet layout: <country>/positive/<name>, the same names in every country."""
    from kvrel.io import FormatError, document_images
    from kvrel.scoring import score_directories

    url, _ = api
    images, gt = tmp_path / "images", tmp_path / "gt"
    for country in ("alb", "fin"):
        (images / country / "positive").mkdir(parents=True)
        (gt / country / "positive").mkdir(parents=True)
        for n in ("same", "other"):
            Image.new("RGB", (400, 300), "white").save(images / country / "positive" / f"{n}.png")
        (gt / country / "positive" / "same.json").write_text(
            json.dumps({"blocks": [], "relations": []}), encoding="utf-8")
    assert sorted(document_images(images, gt)) == ["alb/positive/same", "fin/positive/same"]

    stats = evaluate(url, images, tmp_path / "answers", startup_timeout=20, only_with_gt=gt)
    assert stats["answered"] == 2
    res = validate_directory(tmp_path / "answers", images, gt)
    assert res["ok"] == ["alb/positive/same", "fin/positive/same"]
    report = score_directories(gt, tmp_path / "answers")
    assert report["counts"]["missing"] == 0 and report["counts"]["unmatched_prediction_files"] == 0

    # two images that are one document (same path, another extension) are refused
    Image.new("RGB", (10, 10)).save(images / "alb" / "positive" / "same.jpg")
    with pytest.raises(FormatError, match="alb/positive/same"):
        document_images(images)


def test_progress_lines_and_per_image_timings(api, tmp_path, capsys):
    import csv

    url, _ = api
    images = tmp_path / "images"
    _images(images, 6)
    stats = evaluate(url, images, tmp_path / "out", concurrency=3, startup_timeout=20,
                     timings=tmp_path / "work" / "timings.csv")
    log = capsys.readouterr().err
    assert "API ready after" in log and "7/7 (100%)  failed 0" in log and "ETA" in log
    rows = list(csv.DictReader(open(tmp_path / "work" / "timings.csv", encoding="utf-8")))
    assert all(r["status"] == "ok" for r in rows)       # a broken image gets an empty answer
    assert {r["image"] for r in rows} == {f"doc{k:02d}.png" for k in range(6)} | {"broken.jpg"}
    assert all(float(r["seconds"]) > 0 for r in rows)
    starts = [float(r["start"]) for r in rows]
    assert starts == sorted(starts)
    assert stats["answered"] == 7 and stats["failed"] == 0 and stats["concurrency"] == 3
    assert stats["request_seconds"]["p50"] <= stats["request_seconds"]["max"]
    assert len(stats["slowest"]) == 5


def test_api_logs_one_timing_line_per_batch(api, tmp_path, capsys):
    url, engine = api
    images = tmp_path / "images"
    _images(images, 5)
    evaluate(url, images, tmp_path / "out", concurrency=5, startup_timeout=20)
    lines = [ln for ln in capsys.readouterr().err.splitlines() if "[kvrel serve] batch of" in ln]
    assert len(lines) == len(engine.batches)
    assert sum(int(ln.split("batch of ")[1].split(":")[0]) for ln in lines) == 5
    assert all("OCR 0." in ln and "blocks+relations" in ln and "tokens 20-20" in ln for ln in lines)


def test_a_full_load_runs_in_full_batches(tmp_path):
    """8 requests in flight: the batches stay full instead of alternating 1 and 7
    (one request left over from the previous round starting a batch alone)."""
    engine = StubEngine()
    app = create_app(Pipeline(engine, max_batch=8, max_wait=0.5))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        images = tmp_path / "images"
        _images(images, 24)
        evaluate(f"http://127.0.0.1:{port}", images, tmp_path / "out", concurrency=8,
                 startup_timeout=20)
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    assert sum(engine.batches) == 24 and len(engine.batches) <= 4, engine.batches
