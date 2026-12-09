"""dots.ocr runner: images -> OCR boxes (text + rectangle in image pixels).

Built only on the public dots.ocr release -- code (MIT):
https://github.com/rednote-hilab/dots.ocr, weights:
https://huggingface.co/rednote-hilab/dots.ocr -- run through vLLM's offline API
(vLLM supports the model natively since 0.11.0). No server, no network.

One layout+text pass per image. Images are sent in chunks so vLLM can batch
them (the competition limit is an *average* time per document), and outputs are
written chunk by chunk so a run stopped by the time limit keeps what it finished.

The pure parts (resize rule, coordinate mapping, text cleanup, parsing) need no
GPU and are unit-tested; ``DotsOcr`` imports vLLM lazily.
"""
from __future__ import annotations

import base64
import html
import io
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kvrel.io import FormatError, list_images
from kvrel.schema import OcrBox

# --------------------------------------------------------------------------- #
# prompt and resize rule of the public release
# --------------------------------------------------------------------------- #
# ``prompt_layout_all_en`` from dots_ocr/utils/prompts.py (MIT): layout elements
# with bbox, category and text in one pass.
LAYOUT_PROMPT = """Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: The entire output must be a single JSON object.
"""

# the official client puts the image placeholder tokens before the prompt
IMAGE_PREFIX = "<|img|><|imgpad|><|endofimg|>"

FACTOR = 28
MIN_PIXELS = 3136
MAX_PIXELS = 11289600


# one image token per 28x28 pixels; room kept for the prompt text
PIXELS_PER_TOKEN = FACTOR * FACTOR
PROMPT_TOKENS = 512


def image_pixel_budget(max_model_len: int, max_tokens: int) -> int:
    """Largest image area whose tokens, plus prompt and output, fit the context.

    dots.ocr accepts up to 11.3 MP (~14k image tokens); a phone photo at that size
    would not fit an 8k context, so images are downscaled to this budget.
    """
    budget = (max_model_len - max_tokens - PROMPT_TOKENS) * PIXELS_PER_TOKEN
    if budget < MIN_PIXELS:
        raise ValueError(f"max_model_len {max_model_len} leaves no room for an image "
                         f"after {max_tokens} output tokens")
    return min(MAX_PIXELS, budget)


def smart_resize(height: int, width: int, factor: int = FACTOR,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """Model input size: both sides multiples of ``factor``, area within bounds.

    The model returns boxes in this resized frame. Resizing the image to exactly
    this size before sending it makes the frame explicit (the model-side resize
    is then a no-op), so mapping back to the original image is a plain scale.
    """
    if min(height, width) <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"aspect ratio too large: {width}x{height}")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


# --------------------------------------------------------------------------- #
# output parsing
# --------------------------------------------------------------------------- #
def _salvage_cells(s: str) -> list[dict]:
    """Every complete ``{...}`` object with a ``bbox`` in a (possibly truncated)
    output -- a capped or runaway generation still yields what it finished."""
    out: list[dict] = []
    stack: list[int] = []
    in_str = esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            try:
                obj = json.loads(s[start:i + 1])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "bbox" in obj:
                out.append(obj)
    return out


def parse_layout(raw: str) -> list[dict]:
    """Model text -> list of layout cells (dicts with bbox / category / text)."""
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
    try:
        data: Any = json.loads(s)
    except json.JSONDecodeError:
        return _salvage_cells(s)
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        data = lists[0] if len(lists) == 1 else ([data] if "bbox" in data else [])
    if not isinstance(data, list):
        return []
    return [c for c in data if isinstance(c, dict)]


_BR = re.compile(r"<br\s*/?>", re.I)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
_BULLET = re.compile(r"^\s*[-*+]\s+", re.M)
_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")


def clean_markdown(text: str) -> str:
    """Drop Markdown markup (bold, headings, bullets, escapes) -- it takes no
    space on the document, so it must not count when placing block cuts."""
    t = _BR.sub("\n", text)
    t = t.replace("**", "").replace("__", "")
    t = _HEADING.sub("", t)
    t = _BULLET.sub("", t)
    t = _ESCAPE.sub(r"\1", t)
    return "\n".join(line.strip() for line in t.splitlines() if line.strip())


def table_to_text(markup: str) -> str:
    """HTML table -> one line per row, cells separated by a double space."""
    t = re.sub(r"</t[dh]\s*>", "  ", markup, flags=re.I)
    t = re.sub(r"</tr\s*>|<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", "", t)
    t = html.unescape(t)
    lines = [re.sub(r"[ \t]{3,}", "  ", line).strip() for line in t.splitlines()]
    return "\n".join(line for line in lines if line)


def cells_to_boxes(cells: list[dict], scale_x: float, scale_y: float,
                   width: float, height: float) -> list[OcrBox]:
    """Layout cells (model-input frame) -> OCR boxes in original image pixels."""
    out: list[OcrBox] = []
    for c in cells:
        category = str(c.get("category") or "Text")
        if category == "Picture":
            continue
        text = c.get("text")
        bbox = c.get("bbox")
        if not isinstance(text, str) or not text.strip():
            continue
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((x1 * scale_x, x2 * scale_x))
        y1, y2 = sorted((y1 * scale_y, y2 * scale_y))
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        text = table_to_text(text) if category == "Table" else clean_markdown(text)
        if text:
            out.append(OcrBox(text=text, box=(x1, y1, x2 - x1, y2 - y1), category=category))
    return out


# --------------------------------------------------------------------------- #
# OCR files
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Generation:
    """One model output: the text, the tokens generated and why it stopped
    (``"stop"``: finished; ``"length"``: hit the output cap, so truncated)."""
    text: str
    tokens: int | None = None
    finish_reason: str | None = None


def _as_generation(out) -> Generation:
    return out if isinstance(out, Generation) else Generation(str(out or ""))


def generation_summary(gens: list[tuple[str, Generation]], max_tokens) -> dict:
    """Token use over documents: percentiles, and which ones hit the cap."""
    counted = [(d, g) for d, g in gens if g.tokens is not None]
    out: dict[str, Any] = {"max_tokens": max_tokens}
    if not counted:
        return out
    tokens = sorted(g.tokens for _, g in counted)

    def pct(q):
        return tokens[min(len(tokens) - 1, int(round(q * (len(tokens) - 1))))]

    capped = sorted(d for d, g in counted if g.finish_reason == "length")
    out.update({"tokens_mean": round(sum(tokens) / len(tokens), 1), "tokens_p50": pct(0.5),
                "tokens_p95": pct(0.95), "tokens_p99": pct(0.99), "tokens_max": tokens[-1],
                "hit_cap": len(capped), "hit_cap_documents": capped[:50]})
    return out


def save_ocr(path: str | Path, width: float, height: float, boxes: list[OcrBox],
             raw: str | None = None, generation: Generation | None = None,
             max_tokens: int | None = None) -> None:
    data: dict[str, Any] = {
        "image": {"width": width, "height": height},
        "ocr": [{"text": b.text, "box": [round(v, 1) for v in b.box], "category": b.category}
                for b in boxes],
    }
    if generation is not None and generation.tokens is not None:
        data["generation"] = {"tokens": generation.tokens,
                              "finish_reason": generation.finish_reason,
                              "max_tokens": max_tokens}
    if raw is not None:
        data["raw"] = raw            # kept for debugging merge/split errors
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_generation(path: str | Path) -> Generation | None:
    """Token use recorded in an OCR file (None for files written without it)."""
    g = json.loads(Path(path).read_text(encoding="utf-8")).get("generation")
    return Generation("", g.get("tokens"), g.get("finish_reason")) if g else None


def load_ocr(path: str | Path) -> tuple[float, float, list[OcrBox]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    image = data.get("image") or {}
    boxes = [OcrBox(text=str(o["text"]), box=tuple(float(v) for v in o["box"]),
                    category=str(o.get("category") or "Text"))
             for o in data.get("ocr", []) if o.get("text")]
    return float(image.get("width") or 0), float(image.get("height") or 0), boxes


# --------------------------------------------------------------------------- #
# inference (GPU)
# --------------------------------------------------------------------------- #
def _png_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def prepare_image(path: str | Path, max_pixels: int = MAX_PIXELS):
    """Load an image and resize it to the model input size.

    Returns (resized image, original width, original height, scale_x, scale_y),
    where scale maps model-frame coordinates back to original pixels.
    """
    from PIL import Image

    with Image.open(path) as im:
        return prepare_pil(im, max_pixels)


def prepare_pil(image, max_pixels: int = MAX_PIXELS):
    """:func:`prepare_image` for an image already in memory (PIL)."""
    from PIL import Image

    img = image.convert("RGB")
    width, height = img.size
    rh, rw = smart_resize(height, width, max_pixels=max_pixels)
    if (rw, rh) != (width, height):
        img = img.resize((rw, rh), Image.BICUBIC)
    return img, width, height, width / rw, height / rh


class DotsOcr:
    """dots.ocr through vLLM's offline API (no server, no network)."""

    def __init__(self, model_dir: str | Path, *, max_tokens: int = 4096,
                 max_model_len: int = 8192, gpu_memory_utilization: float = 0.80,
                 seed: int = 0) -> None:
        from vllm import LLM, SamplingParams

        self.max_pixels = image_pixel_budget(max_model_len, max_tokens)
        self.max_tokens = max_tokens
        self._llm = LLM(model=str(model_dir), trust_remote_code=True,
                        max_model_len=max_model_len,
                        gpu_memory_utilization=gpu_memory_utilization,
                        limit_mm_per_prompt={"image": 1}, seed=seed,
                        # vLLM sizes its working memory for the largest image
                        # the processor accepts (MAX_PIXELS, ~14,400 tokens);
                        # we never send more than max_pixels (~3,600 tokens),
                        # so tell it, and the memory goes to the KV cache
                        mm_processor_kwargs={"max_pixels": self.max_pixels})
        # sampling of the public parser; max_tokens is capped well below its
        # default to bound runaway repetitions on ID-sized pages
        self._params = SamplingParams(temperature=0.1, top_p=1.0, max_tokens=max_tokens)

    def __call__(self, images: list) -> list[Generation]:
        conversations = [[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _png_data_url(img)}},
            {"type": "text", "text": IMAGE_PREFIX + LAYOUT_PROMPT},
        ]}] for img in images]
        outputs = self._llm.chat(conversations, self._params,
                                 chat_template_content_format="string", use_tqdm=False)
        out = []
        for o in outputs:
            c = o.outputs[0] if o.outputs else None
            out.append(Generation(c.text, len(c.token_ids), c.finish_reason) if c is not None
                       else Generation(""))
        return out

    def close(self) -> None:
        """Stop vLLM's engine process. Left to Python's exit, the process is
        ended before vLLM's own clean-up runs, and vLLM logs an "Engine core proc
        died unexpectedly" error although nothing went wrong."""
        llm, self._llm = self._llm, None
        if llm is None:
            return
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:          # best effort: the process is exiting anyway
            pass

    def __enter__(self) -> "DotsOcr":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def ocr_directory(images_dir: str | Path, out_dir: str | Path | None, engine, *,
                  chunk: int = 32, keep_raw: bool = True, sink=None,
                  recursive: bool = False, only=None) -> dict[str, float]:
    """OCR every image in ``images_dir``.

    ``engine`` maps a list of prepared images to model outputs (``DotsOcr``
    in production, a stub in tests): :class:`Generation` objects, or plain
    strings when token counts are unknown. Each document goes to
    ``sink(doc_id, width, height, boxes, generation, image_path)``; by default
    that writes ``out_dir/<id>.json``. The returned stats include token use
    (``generation_summary``). An unreadable image, or a chunk the engine fails on,
    yields an empty result so every input still gets an output. With
    ``recursive``, images in sub-folders are read too and the document id is
    the relative path (``GRC/doc1``), so the output mirrors the sub-folders.
    ``only`` restricts the run to those image paths.
    """
    if sink is None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def sink(doc_id, width, height, boxes, gen, image_path):
            target = out_dir / f"{doc_id}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            save_ocr(target, width, height, boxes,
                     gen.text if keep_raw else None, gen, max_tokens)

    root = Path(images_dir)
    paths = list_images(root, recursive)

    def rel(path: Path) -> str:                 # names repeat across folders: say which one
        return path.relative_to(root).as_posix()
    if only is not None:
        keep = {Path(p) for p in only}
        paths = [p for p in paths if p in keep]
    if recursive:                               # ids are relative paths without extension
        keys: dict[str, Path] = {}
        for p in paths:
            k = p.relative_to(root).with_suffix("").as_posix()
            if k in keys:
                raise FormatError(f"two images are document {k!r}: {rel(keys[k])} and {rel(p)}")
            keys[k] = p
    else:
        seen: dict[str, Path] = {}
        for p in paths:
            if p.stem in seen:
                print(f"[kvrel] {rel(seen[p.stem])} and {rel(p)} share the id {p.stem!r}: "
                      "the second output overwrites the first", file=sys.stderr)
            seen[p.stem] = p

    def doc_id(path: Path) -> str:
        return path.relative_to(root).with_suffix("").as_posix() if recursive else path.stem

    max_pixels = getattr(engine, "max_pixels", MAX_PIXELS)
    max_tokens = getattr(engine, "max_tokens", None)
    gens: list[tuple[str, Generation]] = []
    t0 = time.perf_counter()
    for i in range(0, len(paths), chunk):
        batch, prepared = [], []
        for path in paths[i:i + chunk]:
            try:
                prepared.append(prepare_image(path, max_pixels))
                batch.append(path)
            except Exception as exc:                # unreadable image: empty output
                print(f"[kvrel] cannot read {rel(path)}: {exc}", file=sys.stderr)
                sink(doc_id(path), 0, 0, [], Generation(""), path)
        if not batch:
            continue
        try:
            raws = engine([p[0] for p in prepared])
        except Exception as exc:                    # keep going: empty outputs for this chunk
            print(f"[kvrel] OCR failed on a chunk of {len(batch)}: {exc}", file=sys.stderr)
            raws = [""] * len(batch)
        for path, (_, width, height, sx, sy), raw in zip(batch, prepared, raws):
            gen = _as_generation(raw)
            gens.append((doc_id(path), gen))
            if gen.finish_reason == "length":
                print(f"[kvrel] {rel(path)}: output hit the {max_tokens}-token cap "
                      "(truncated; complete cells kept)", file=sys.stderr)
            boxes = cells_to_boxes(parse_layout(gen.text), sx, sy, width, height)
            sink(doc_id(path), width, height, boxes, gen, path)
    seconds = time.perf_counter() - t0
    return {"documents": len(paths), "seconds": seconds,
            "seconds_per_document": seconds / len(paths) if paths else 0.0,
            **generation_summary(gens, max_tokens)}
