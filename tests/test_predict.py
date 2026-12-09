"""predict: images -> valid competition JSON, with a stub OCR engine (no GPU)."""
import json

import pytest

from kvrel.blocks import build_blocks
from kvrel.predict import predict_directory
from kvrel.schema import OcrBox
from kvrel.scoring import validate_directory


def test_multi_line_box_becomes_line_blocks():
    # without a usable image the builder falls back to equal-height lines
    blocks = build_blocks([OcrBox("Address\nMAIN ST 5", (10, 20, 100, 40)),
                           OcrBox("Sex", (10, 80, 30, 10))], None)
    assert [(b.id, b.text) for b in blocks] == [("1", "Address"), ("2", "MAIN ST 5"), ("3", "Sex")]
    assert blocks[0].bbox == (10, 20, 100, 20)
    assert blocks[1].bbox == (10, 40, 100, 20)


def test_predict_directory_writes_valid_outputs(tmp_path):
    from PIL import Image

    images, out, ocr = tmp_path / "input", tmp_path / "output", tmp_path / "ocr"
    images.mkdir()
    Image.new("RGB", (1000, 600), "white").save(images / "doc1.jpg")
    Image.new("RGB", (800, 500), "white").save(images / "doc2.jpg")
    (images / "broken.jpg").write_bytes(b"not an image")

    def stub(batch):
        return [json.dumps([{"bbox": [10, 10, 300, 60], "category": "Text",
                             "text": "**Surname**<br>SALA PONS"}]) for _ in batch]

    stats = predict_directory(images, out, stub, chunk=1, ocr_dir=ocr)
    assert stats["documents"] == 3
    res = validate_directory(out, images)
    assert sorted(res["ok"]) == ["broken", "doc1", "doc2"] and not res["invalid"]
    doc1 = json.loads((out / "doc1.json").read_text(encoding="utf-8"))
    assert [b["text"] for b in doc1["blocks"]] == ["Surname", "SALA PONS"]
    assert doc1["relations"] == []
    assert json.loads((out / "broken.json").read_text(encoding="utf-8"))["blocks"] == []
    assert (ocr / "doc1.json").exists()


def test_failed_chunk_still_yields_outputs(tmp_path):
    from PIL import Image

    images, out = tmp_path / "input", tmp_path / "output"
    images.mkdir()
    Image.new("RGB", (400, 300), "white").save(images / "a.jpg")

    def broken_engine(batch):
        raise RuntimeError("CUDA out of memory")

    predict_directory(images, out, broken_engine)
    assert validate_directory(out, images)["ok"] == ["a"]


def test_png_and_other_formats_are_inputs(tmp_path):
    from PIL import Image

    images, out = tmp_path / "input", tmp_path / "output"
    images.mkdir()
    Image.new("RGB", (400, 300), "white").save(images / "a.png")
    Image.new("RGB", (400, 300), "white").save(images / "b.TIF")
    (images / "notes.txt").write_text("not an image")

    predict_directory(images, out, lambda batch: ["[]"] * len(batch))
    assert validate_directory(out, images)["ok"] == ["a", "b"]
    assert sorted(p.name for p in out.iterdir()) == ["a.json", "b.json"]


def test_a_failing_document_gets_an_empty_prediction(tmp_path, monkeypatch):
    from PIL import Image

    import kvrel.predict as predict

    images, out = tmp_path / "input", tmp_path / "output"
    images.mkdir()
    for name in ("a", "b"):
        Image.new("RGB", (400, 300), "white").save(images / f"{name}.jpg")
    calls = []

    def flaky(boxes, gray):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return []

    monkeypatch.setattr(predict, "build_blocks", flaky)
    cell = json.dumps([{"bbox": [0, 0, 100, 50], "category": "Text", "text": "X"}])
    predict_directory(images, out, lambda batch: [cell] * len(batch))
    assert validate_directory(out, images)["ok"] == ["a", "b"]
