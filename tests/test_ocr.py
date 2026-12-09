"""OCR step: the parts that need no GPU (resize rule, mapping, cleanup, parsing)."""
import json

import pytest

from kvrel.ocr import (FACTOR, MAX_PIXELS, MIN_PIXELS, cells_to_boxes, clean_markdown,
                       load_ocr, ocr_directory, parse_layout, smart_resize, table_to_text)


# --------------------------------------------------------------------------- #
# resize rule
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("h,w", [(600, 1000), (1200, 1900), (40, 60), (5000, 8000), (28, 28)])
def test_smart_resize_bounds_and_factor(h, w):
    rh, rw = smart_resize(h, w)
    assert rh % FACTOR == 0 and rw % FACTOR == 0
    assert MIN_PIXELS <= rh * rw <= MAX_PIXELS


@pytest.mark.parametrize("h,w", [(600, 1000), (5000, 8000), (40, 60)])
def test_smart_resize_is_idempotent(h, w):
    # resizing to the model size first must make the model-side resize a no-op
    rh, rw = smart_resize(h, w)
    assert smart_resize(rh, rw) == (rh, rw)


def test_smart_resize_example():
    assert smart_resize(600, 1000) == (588, 1008)


def test_extreme_aspect_ratio_is_rejected():
    with pytest.raises(ValueError):
        smart_resize(10, 3000)


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
CELLS = [{"bbox": [10, 20, 110, 40], "category": "Text", "text": "Surname"},
         {"bbox": [10, 50, 160, 70], "category": "Text", "text": "SALA PONS"}]


def test_parse_plain_list():
    assert parse_layout(json.dumps(CELLS)) == CELLS


def test_parse_code_fence_and_wrapped_dict():
    assert parse_layout("```json\n" + json.dumps(CELLS) + "\n```") == CELLS
    assert parse_layout(json.dumps({"layout": CELLS})) == CELLS


def test_parse_truncated_output_keeps_complete_cells():
    truncated = json.dumps(CELLS)[:-30]          # cut inside the second cell
    assert parse_layout(truncated) == CELLS[:1]


def test_parse_garbage():
    assert parse_layout("") == []
    assert parse_layout("no json here") == []
    assert parse_layout('"just a string"') == []


# --------------------------------------------------------------------------- #
# text cleanup
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,clean", [
    ("**FECHA DE NACIMIENTO:** 17-JUN-1966", "FECHA DE NACIMIENTO: 17-JUN-1966"),
    ("# REPUBLICA DE PANAMA", "REPUBLICA DE PANAMA"),
    ("- SALA PONS", "SALA PONS"),
    ("NUM\\_SOPORT", "NUM_SOPORT"),
    ("1. Surname", "1. Surname"),                # numbered field labels stay
    ("Address<br>MAIN ST 5", "Address\nMAIN ST 5"),
])
def test_clean_markdown(raw, clean):
    assert clean_markdown(raw) == clean


def test_table_to_text_one_line_per_row():
    markup = ("<table><tr><td>Sex</td><td>Nationality</td></tr>"
              "<tr><td>F</td><td>ESP</td></tr></table>")
    assert table_to_text(markup) == "Sex  Nationality\nF  ESP"


# --------------------------------------------------------------------------- #
# mapping to original pixels
# --------------------------------------------------------------------------- #
def test_cells_to_boxes_scales_and_filters():
    cells = [
        {"bbox": [0, 0, 504, 294], "category": "Text", "text": "**Surname**"},
        {"bbox": [0, 0, 100, 100], "category": "Picture"},
        {"bbox": [0, 0, 100, 100], "category": "Text", "text": "   "},
        {"bbox": [0, 0, 100], "category": "Text", "text": "bad bbox"},
        {"bbox": [900, 500, 2000, 900], "category": "Text", "text": "clamped"},
    ]
    boxes = cells_to_boxes(cells, 1000 / 1008, 600 / 588, 1000, 600)
    assert [b.text for b in boxes] == ["Surname", "clamped"]
    x, y, w, h = boxes[0].box
    assert (x, y) == (0, 0) and w == pytest.approx(500) and h == pytest.approx(300)
    cx, cy, cw, ch = boxes[1].box
    assert cx + cw == pytest.approx(1000) and cy + ch == pytest.approx(600)


# --------------------------------------------------------------------------- #
# directory run with a stub engine (no GPU)
# --------------------------------------------------------------------------- #
def test_ocr_directory_with_stub_engine(tmp_path):
    from PIL import Image

    images, out = tmp_path / "input", tmp_path / "ocr"
    images.mkdir()
    Image.new("RGB", (1000, 600), "white").save(images / "doc1.jpg")
    (images / "broken.jpg").write_bytes(b"not an image")

    seen_sizes = []

    def stub(batch):
        seen_sizes.extend(img.size for img in batch)
        return [json.dumps([{"bbox": [504, 294, 1008, 588], "category": "Text", "text": "X"}])
                for _ in batch]

    stats = ocr_directory(images, out, stub, chunk=8)
    assert stats["documents"] == 2
    assert seen_sizes == [(1008, 588)]           # sent at the model input size
    width, height, boxes = load_ocr(out / "doc1.json")
    assert (width, height) == (1000, 600)
    assert boxes[0].box == pytest.approx((500, 300, 500, 300), abs=0.1)
    assert load_ocr(out / "broken.json")[2] == []


def test_phone_photo_fits_the_context():
    from kvrel.ocr import PIXELS_PER_TOKEN, PROMPT_TOKENS, image_pixel_budget

    budget = image_pixel_budget(8192, 4096)
    rh, rw = smart_resize(3000, 4000, max_pixels=budget)        # 12 MP phone photo
    assert rh * rw // PIXELS_PER_TOKEN + PROMPT_TOKENS + 4096 <= 8192
    with pytest.raises(ValueError):
        image_pixel_budget(4096, 4096)


def test_token_use_is_recorded_and_summarised(tmp_path):
    from PIL import Image

    from kvrel.cli import main
    from kvrel.ocr import Generation, load_generation

    images, out = tmp_path / "input", tmp_path / "ocr"
    images.mkdir()
    for name in ("a", "b", "c"):
        Image.new("RGB", (400, 300), "white").save(images / f"{name}.jpg")
    cell = json.dumps([{"bbox": [0, 0, 100, 50], "category": "Text", "text": "X"}])

    class Engine:
        max_tokens = 64

        def __call__(self, batch):
            return [Generation(cell, 20, "stop"), Generation(cell[:-5] + " < < <", 64, "length"),
                    Generation(cell, 30, "stop")][:len(batch)]

    stats = ocr_directory(images, out, Engine(), chunk=3)
    assert stats["hit_cap"] == 1 and stats["hit_cap_documents"] == ["b"]
    assert stats["tokens_max"] == 64 and stats["max_tokens"] == 64
    assert load_generation(out / "a.json") == Generation("", 20, "stop")
    saved = json.loads((out / "b.json").read_text(encoding="utf-8"))
    assert saved["generation"] == {"tokens": 64, "finish_reason": "length", "max_tokens": 64}
    assert main(["ocr-stats", "--ocr", str(out)]) == 0


def test_messages_name_the_image_by_its_path_below_the_folder(tmp_path, capsys):
    from PIL import Image

    from kvrel.ocr import Generation

    images, out = tmp_path / "IDNet", tmp_path / "ocr"
    for t in ("grc", "esp"):
        (images / t / "positive").mkdir(parents=True)
        Image.new("RGB", (400, 300), "white").save(images / t / "positive" / "same.png")
    (images / "esp" / "positive" / "broken.png").write_bytes(b"not an image")
    cell = json.dumps([{"bbox": [0, 0, 100, 50], "category": "Text", "text": "X"}])

    def engine(batch):                          # every image runs into the cap
        return [Generation(cell[:-5] + " < < <", 64, "length")] * len(batch)

    ocr_directory(images, out, engine, recursive=True)
    err = capsys.readouterr().err
    assert "grc/positive/same.png: output hit the" in err
    assert "esp/positive/same.png: output hit the" in err
    assert "cannot read esp/positive/broken.png" in err


def test_plain_string_engines_still_work(tmp_path):
    from PIL import Image

    images, out = tmp_path / "input", tmp_path / "ocr"
    images.mkdir()
    Image.new("RGB", (400, 300), "white").save(images / "a.jpg")
    stats = ocr_directory(images, out, lambda batch: ["[]"] * len(batch))
    assert "tokens_max" not in stats
    assert "generation" not in json.loads((out / "a.json").read_text(encoding="utf-8"))


def test_recursive_ocr_mirrors_sub_folders(tmp_path):
    from PIL import Image

    from kvrel.io import FormatError

    images, out = tmp_path / "train", tmp_path / "ocr"
    for t in ("GRC", "ESP"):
        (images / t).mkdir(parents=True)
        Image.new("RGB", (400, 300), "white").save(images / t / f"{t.lower()}1.png")
    stats = ocr_directory(images, out, lambda b: ["[]"] * len(b), recursive=True)
    assert stats["documents"] == 2
    assert (out / "GRC" / "grc1.json").exists() and (out / "ESP" / "esp1.json").exists()
    assert ocr_directory(images, tmp_path / "flat", lambda b: ["[]"] * len(b))["documents"] == 0

    Image.new("RGB", (400, 300), "white").save(images / "ESP" / "grc1.jpg")   # name of a GRC image
    assert ocr_directory(images, out, lambda b: ["[]"] * len(b), recursive=True)["documents"] == 3
    assert (out / "ESP" / "grc1.json").exists() and (out / "GRC" / "grc1.json").exists()

    Image.new("RGB", (400, 300), "white").save(images / "ESP" / "grc1.png")   # same folder too
    with pytest.raises(FormatError, match="ESP/grc1"):
        ocr_directory(images, out, lambda b: ["[]"] * len(b), recursive=True)


def test_only_the_images_with_ground_truth(tmp_path):
    from PIL import Image

    from kvrel.io import document_key, list_images, pair_documents

    images, gt = tmp_path / "images", tmp_path / "gt"
    for c in ("alb", "esp"):
        (images / c / "positive").mkdir(parents=True)
        (gt / c / "positive").mkdir(parents=True)
        for n in ("x", "y"):
            Image.new("RGB", (400, 300), "white").save(images / c / "positive" / f"{n}.png")
    (gt / "alb" / "positive" / "x.json").write_text("{}", encoding="utf-8")
    (gt / "esp" / "positive" / "x.json").write_text("{}", encoding="utf-8")
    keys = [document_key(p, gt) for p in gt.rglob("*.json")]
    only = pair_documents(keys, list_images(images, True), images, "images").values()
    stats = ocr_directory(images, tmp_path / "ocr", lambda b: ["[]"] * len(b),
                          recursive=True, only=only)
    assert stats["documents"] == 2
    assert sorted(document_key(p, tmp_path / "ocr") for p in (tmp_path / "ocr").rglob("*.json")) \
        == ["alb/positive/x", "esp/positive/x"]


def test_closing_stops_the_vllm_engine_once():
    """A clean stop shuts vLLM's engine down before Python exits (no error line)."""
    from types import SimpleNamespace

    from kvrel.ocr import DotsOcr

    calls = []
    engine = DotsOcr.__new__(DotsOcr)          # no vLLM here: a stand-in LLM
    engine._llm = SimpleNamespace(llm_engine=SimpleNamespace(
        engine_core=SimpleNamespace(shutdown=lambda: calls.append(1))))
    with engine:
        pass
    engine.close()
    assert calls == [1]


@pytest.mark.parametrize("env, expected", [(None, 0.80), ("0.9", 0.9), (" 0.55 ", 0.55)])
def test_gpu_share_comes_from_the_environment(tmp_path, monkeypatch, env, expected):
    """vLLM's share of GPU memory can be set without rebuilding the image."""
    import kvrel.ocr
    from kvrel.cli import main

    seen = {}

    class FakeEngine:
        def __init__(self, model_dir, **kwargs):
            seen.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(kvrel.ocr, "DotsOcr", FakeEngine)
    monkeypatch.setattr(kvrel.ocr, "ocr_directory", lambda *a, **k: {})
    if env is None:
        monkeypatch.delenv("KVREL_GPU_MEMORY_UTILIZATION", raising=False)
    else:
        monkeypatch.setenv("KVREL_GPU_MEMORY_UTILIZATION", env)
    (tmp_path / "images").mkdir()
    assert main(["ocr", "--images", str(tmp_path / "images"), "--out", str(tmp_path / "o"),
                 "--model-dir", "m"]) == 0
    assert seen["gpu_memory_utilization"] == expected

    # an explicit option still wins over the environment
    main(["ocr", "--images", str(tmp_path / "images"), "--out", str(tmp_path / "o"), "--model-dir", "m",
          "--gpu-memory-utilization", "0.7"])
    assert seen["gpu_memory_utilization"] == 0.7


@pytest.mark.parametrize("bad", ["lots", "0", "1.5"])
def test_gpu_share_refuses_nonsense(monkeypatch, bad):
    from kvrel.cli import main

    monkeypatch.setenv("KVREL_GPU_MEMORY_UTILIZATION", bad)
    with pytest.raises(SystemExit, match="KVREL_GPU_MEMORY_UTILIZATION"):
        main(["score", "--gt", "x", "--pred", "y"])
