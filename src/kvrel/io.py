"""JSON I/O for ground-truth documents and predictions.

One JSON file per document, in the competition output format::

    {
      "blocks": [
        {"id": 1, "box": [412, 188, 236, 24], "text": "Priimek/Surname"},
        {"id": 2, "box": [418, 220, 160, 30]},
        {"id": 3, "box": [418, 256, 172, 30]}
      ],
      "relations": [{"labels": [1], "values": [2, 3]}]
    }

``box`` is an axis-aligned rectangle ``[x, y, width, height]`` in pixel
coordinates of the given image. ``text`` is optional. A relation joins one or
more label blocks to one or more value blocks; a block may appear in several
relations. Block ids may be integers or strings.

Ground truth uses the same layout and also needs its template, either as a
top-level ``"template"`` key or, failing that, from the name of the sub-folder
the file sits in. An optional ``"image": {"width": W, "height": H}`` carries the
image size.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from kvrel.schema import Block, Document, Relation


# image files read from the input folder (any format Pillow decodes; case-insensitive)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def list_images(folder: str | Path, recursive: bool = False) -> list[Path]:
    """Images in ``folder`` (top level, or every sub-folder too), sorted."""
    folder = Path(folder)
    found = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in found if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def files_by_stem(paths, what: str) -> dict[str, Path]:
    """Map file stem -> path; two files with one stem cannot be told apart."""
    out: dict[str, Path] = {}
    for p in paths:
        if p.stem in out:
            raise FormatError(f"two {what} named {p.stem!r}: {out[p.stem]} and {p}")
        out[p.stem] = p
    return out


def document_key(path: str | Path, root: str | Path) -> str:
    """A document's key in a data set: its path below the set's root, without
    the extension (``alb/positive/doc1``)."""
    return Path(path).relative_to(root).with_suffix("").as_posix()


def pair_documents(keys, paths, root: str | Path, what: str) -> dict[str, Path]:
    """Files (images, OCR files) under ``root`` for the documents ``keys``.

    A document's file is the one at the same path below ``root`` (keys as in
    :func:`document_key`), so file names may repeat across folders. If no
    document finds one that way (a flat folder, another layout), files are paired
    by file name alone, which must then be unique among the files and among the
    documents; anything else is refused rather than guessed.
    """
    keys = list(keys)
    files = {document_key(p, root): Path(p) for p in paths}
    exact = {k: files[k] for k in keys if k in files}
    if exact or not files:
        return exact
    hint = (f"the {what} in {root} are not in the same folders as the documents, so they "
            "would be paired by file name, but")
    try:
        by_name = files_by_stem(files.values(), what)
    except FormatError as exc:
        raise FormatError(f"{hint} {exc}: lay the {what} out in the same folders") from None
    names: dict[str, list[str]] = {}
    for k in keys:
        names.setdefault(k.rsplit("/", 1)[-1], []).append(k)
    for name, ks in names.items():
        if len(ks) > 1 and name in by_name:
            raise FormatError(f"{hint} {name!r} names {len(ks)} documents "
                              f"({', '.join(ks[:3])}): lay the {what} out in the same folders")
    return {k: by_name[k.rsplit("/", 1)[-1]] for k in keys if k.rsplit("/", 1)[-1] in by_name}


def document_images(folder: str | Path, only_with_gt: str | Path | None = None) -> dict[str, Path]:
    """The document images of an evaluation set by document key: every image
    under ``folder``, sub-folders included, keyed by its path below ``folder``
    without the extension (:func:`document_key`), so file names may repeat
    across folders. With ``only_with_gt``, only the images that have a
    ground-truth file there (paired as in :func:`pair_documents`)."""
    folder = Path(folder)
    images: dict[str, Path] = {}
    for p in list_images(folder, recursive=True):
        k = document_key(p, folder)
        if k in images:
            raise FormatError(f"two images are document {k!r}: "
                              f"{images[k].relative_to(folder).as_posix()} and {p.relative_to(folder).as_posix()}")
        images[k] = p
    if only_with_gt is not None:
        gt = Path(only_with_gt)
        keep = set(pair_documents([document_key(p, gt) for p in gt.rglob("*.json")],
                                  images.values(), folder, "images").values())
        images = {k: p for k, p in images.items() if p in keep}
    return images


class FormatError(ValueError):
    """The file does not follow the document format."""


def _number(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise FormatError(f"{what} must be a number, got {v!r}")
    try:
        f = float(v)
    except OverflowError:
        f = math.inf
    if not math.isfinite(f):       # NaN, Infinity and huge integers are not coordinates
        raise FormatError(f"{what} must be a finite number, got {str(v)[:20]}")
    return f


def _block_id(v: Any, what: str) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, str)):
        raise FormatError(f"{what} must be an integer or a string, got {str(v)[:20]}")
    return str(v)


def parse_document(data: Any, doc_id: str, *, require_template: bool = False,
                   default_template: str | None = None) -> Document:
    """Validate and convert a decoded JSON object into a :class:`Document`."""
    if not isinstance(data, dict):
        raise FormatError("top level must be a JSON object")

    blocks: list[Block] = []
    seen: set[str] = set()
    raw_blocks = data.get("blocks", [])
    if not isinstance(raw_blocks, list):
        raise FormatError("'blocks' must be a list")
    for i, b in enumerate(raw_blocks):
        if not isinstance(b, dict) or "id" not in b or "box" not in b:
            raise FormatError(f"block #{i} must be an object with 'id' and 'box'")
        bid = _block_id(b["id"], f"block #{i}: 'id'")
        if bid in seen:
            raise FormatError(f"duplicate block id {bid!r}")
        seen.add(bid)
        box = b["box"]
        if not isinstance(box, list) or len(box) != 4:
            raise FormatError(f"block {bid!r}: 'box' must be [x, y, width, height]")
        x, y, w, h = (_number(v, f"block {bid!r} box") for v in box)
        if w < 0 or h < 0:
            raise FormatError(f"block {bid!r}: negative width/height")
        text = b.get("text")
        if text is not None and not isinstance(text, str):
            raise FormatError(f"block {bid!r}: 'text' must be a string")
        blocks.append(Block(id=bid, bbox=(x, y, w, h), text=text))

    relations: list[Relation] = []
    raw_rels = data.get("relations", [])
    if not isinstance(raw_rels, list):
        raise FormatError("'relations' must be a list")
    for i, r in enumerate(raw_rels):
        if not isinstance(r, dict):
            raise FormatError(f"relation #{i} must be an object")
        if "captions" in r and "labels" not in r:
            raise FormatError(f"relation #{i}: the key is 'labels', not 'captions'")
        sides = []
        for side in ("labels", "values"):
            ids = r.get(side)
            if not isinstance(ids, list) or not ids:
                raise FormatError(f"relation #{i}: '{side}' must be a non-empty list of block ids")
            ids = frozenset(_block_id(x, f"relation #{i}: a block id") for x in ids)
            unknown = ids - seen
            if unknown:
                raise FormatError(f"relation #{i}: unknown block ids {sorted(unknown)}")
            sides.append(ids)
        both = sides[0] & sides[1]
        if both:
            raise FormatError(f"relation #{i}: blocks {sorted(both)} are both label and value")
        relations.append(Relation(labels=sides[0], values=sides[1]))

    template = data.get("template") or default_template
    if require_template and not template:
        raise FormatError("ground truth needs a 'template' key or a template sub-folder")

    width = height = None
    image = data.get("image")
    if isinstance(image, dict):
        if "width" in image:
            width = _number(image["width"], "image width")
        if "height" in image:
            height = _number(image["height"], "image height")

    return Document(doc_id=doc_id, blocks=blocks, relations=relations,
                    template=str(template) if template else None,
                    width=width, height=height)


def load_document(path: str | Path, *, require_template: bool = False,
                  default_template: str | None = None) -> Document:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        # ValueError: bad JSON, bad UTF-8, or an integer too long to read;
        # RecursionError: nesting too deep. Either way the file is invalid.
        raise FormatError(f"invalid JSON: {str(exc)[:200]}") from None
    return parse_document(data, path.stem, require_template=require_template,
                          default_template=default_template)


def _out_id(bid: str) -> int | str:
    """Write ids back as integers when they are plain integers (the competition style)."""
    return int(bid) if bid.isdigit() and str(int(bid)) == bid else bid


def _num_out(v: float) -> int | float:
    return int(v) if float(v).is_integer() else v


def _sort_key(bid: str):
    return (0, int(bid), "") if bid.isdigit() else (1, 0, bid)


def document_to_json(doc: Document, *, include_template: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if include_template and doc.template:
        out["template"] = doc.template
    out["blocks"] = [
        {"id": _out_id(b.id), "box": [_num_out(v) for v in b.bbox],
         **({"text": b.text} if b.text is not None else {})}
        for b in doc.blocks
    ]
    out["relations"] = [
        {"labels": [_out_id(x) for x in sorted(r.labels, key=_sort_key)],
         "values": [_out_id(x) for x in sorted(r.values, key=_sort_key)]}
        for r in doc.relations
    ]
    return out


def save_document(doc: Document, path: str | Path) -> None:
    Path(path).write_text(json.dumps(document_to_json(doc), ensure_ascii=False, indent=2),
                          encoding="utf-8")
