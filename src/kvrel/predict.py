"""End-to-end prediction: /input/<id>.<jpg|png|...> -> /output/<id>.json.

image -> dots.ocr boxes -> blocks (``kvrel.blocks``) -> relations -> competition JSON.

Relations come from a trained :class:`kvrel.relations.RelationModel`; without
one, the output holds blocks only (still valid).
"""
from __future__ import annotations

import sys
from pathlib import Path

from kvrel.blocks import build_blocks, load_gray
from kvrel.io import save_document
from kvrel.ocr import ocr_directory, save_ocr
from kvrel.schema import Document


def predict_directory(input_dir: str | Path, output_dir: str | Path, engine, *,
                      chunk: int = 32, ocr_dir: str | Path | None = None,
                      relation_model=None) -> dict[str, float]:
    """Write ``output_dir/<id>.json`` for every image in ``input_dir``.

    Outputs are written chunk by chunk, so a run stopped by the time limit keeps
    what it finished. ``ocr_dir`` optionally keeps the OCR files for debugging.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if ocr_dir is not None:
        Path(ocr_dir).mkdir(parents=True, exist_ok=True)

    max_tokens = getattr(engine, "max_tokens", None)

    def sink(doc_id, width, height, boxes, gen, image_path):
        target = output_dir / f"{doc_id}.json"
        try:
            if ocr_dir is not None:
                save_ocr(Path(ocr_dir) / f"{doc_id}.json", width, height, boxes, gen.text, gen,
                         max_tokens)
            gray = load_gray(image_path) if boxes else None
            blocks = build_blocks(boxes, gray)
            relations = relation_model.predict(blocks) if relation_model is not None else []
            doc = Document(doc_id=doc_id, blocks=blocks, relations=relations,
                           width=width or None, height=height or None)
        except Exception as exc:              # one bad document must not stop the run
            print(f"[kvrel] {doc_id}: {type(exc).__name__}: {exc}; writing an empty prediction",
                  file=sys.stderr)
            doc = Document.empty(doc_id)
        save_document(doc, target)

    return ocr_directory(input_dir, None, engine, chunk=chunk, sink=sink)
