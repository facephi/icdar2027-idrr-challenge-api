"""Competition scorer.

Implements the competition metrics:

* **Unannotated text is ignored**: the ground truth annotates field text only,
  not furniture (titles, the MRZ, ...). A predicted block that overlaps no
  ground-truth block is left out of detection, and a predicted relation none of
  whose blocks overlaps a ground-truth block is left out of R and exact F1.
  A relation that touches annotated text is scored whole, so attaching an
  unannotated block to a real relation still costs.
* **Relation score R** (ranking), in four steps:
  1. block matching: each predicted block is matched to at most one
     ground-truth block at IoU >= 0.50, one-to-one, maximizing total IoU
     (Hungarian); a matched predicted block takes the ground-truth id, an
     unmatched one keeps its own id, which no ground-truth relation contains;
  2. relation similarity: sim(g, p) = J(L(g), L(p)) * J(V(g), V(p));
  3. document score: relations paired one-to-one maximizing total similarity,
     RS(d) = 2 * sum(sim) / (G + P), and 1 when G = P = 0;
  4. final score: mean RS per template, then the mean of the template means.
* **Exact relation F1** (reported with R): a relation counts only when a
  predicted relation has exactly the same label and value blocks.
* **Detection** (reported): block F1 (Hmean) under the step-1 matching.
* **Reading** (reported): 1 - NED averaged over ground-truth blocks; a missed
  block, or a matched block without predicted text, has NED = 1. ``reading``
  compares the raw strings and is the official reading score. Two more
  lenient variants are reported with it: ``reading_nfc`` compares the strings
  after Unicode NFC normalization (a letter written as one code point or as a
  base letter plus a combining accent counts the same), ``reading_nfc_nodiac``
  also removes the diacritics: combining marks after canonical decomposition
  (PEÑA = PENA, ŞAHİN = SAHIN, й = и) and the stroke or bar of letters Unicode
  does not decompose (Ø = O, Ł = L, Đ = D, Ħ = H), and the dotless ı = i.
  Separate letters and ligatures (ß, æ, œ, þ) stay as they are.

Every metric is computed per document, averaged per template, then averaged over
templates, so each template weighs the same. The ranking uses the unrounded
overall R; published scores are rounded to two decimals (``kvrel score`` prints
four, to follow small changes during development).
"""
from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from kvrel.io import FormatError, document_images, document_key, load_document
from kvrel.schema import BBox, Block, Document, Relation

IOU_THRESHOLD = 0.50
METRICS = ("R", "exact_f1", "detection", "reading", "reading_nfc", "reading_nfc_nodiac")
DECIMALS = 2            # published scores; the ranking uses the unrounded R


# --------------------------------------------------------------------------- #
# step 1 -- block matching
# --------------------------------------------------------------------------- #
def _intersects(a: BBox, b: BBox) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)


def annotated_ids(gt: Document, pred: Document) -> set[str]:
    """Ids of predicted blocks that overlap at least one ground-truth block."""
    return {b.id for b in pred.blocks if any(_intersects(b.bbox, g.bbox) for g in gt.blocks)}


def ignore_unannotated(gt: Document, pred: Document) -> Document:
    """The prediction as scored: blocks overlapping no ground-truth block and
    relations made only of such blocks are dropped; other relations stay whole."""
    ids = annotated_ids(gt, pred)
    return Document(doc_id=pred.doc_id,
                    blocks=[b for b in pred.blocks if b.id in ids],
                    relations=[r for r in pred.relations if (r.labels | r.values) & ids],
                    width=pred.width, height=pred.height)


def iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_blocks(gt_blocks: list[Block], pred_blocks: list[Block],
                 threshold: float = IOU_THRESHOLD) -> dict[str, str]:
    """Map predicted block id -> ground-truth block id (one-to-one, max total IoU).

    Pairs below the IoU threshold are not allowed. Setting them to 0 before the
    assignment is exact for a maximum-weight matching: a zero pair adds nothing,
    so it never displaces a valid pair, and it is dropped afterwards.
    """
    if not gt_blocks or not pred_blocks:
        return {}
    w = np.zeros((len(pred_blocks), len(gt_blocks)))
    for i, p in enumerate(pred_blocks):
        for j, g in enumerate(gt_blocks):
            v = iou(p.bbox, g.bbox)
            if v >= threshold:
                w[i, j] = v
    rows, cols = linear_sum_assignment(w, maximize=True)
    return {pred_blocks[i].id: gt_blocks[j].id
            for i, j in zip(rows, cols) if w[i, j] >= threshold and w[i, j] > 0}


# --------------------------------------------------------------------------- #
# steps 2-3 -- relation similarity and document score
# --------------------------------------------------------------------------- #
def jaccard(a: frozenset, b: frozenset) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def relation_similarity(g: Relation, p: Relation) -> float:
    return jaccard(g.labels, p.labels) * jaccard(g.values, p.values)


def _namespaced(gt: Document, pred: Document,
                mapping: dict[str, str]) -> tuple[list[Relation], list[Relation]]:
    """Express both relation sets in one id space.

    Ground-truth ids become ``gt:<id>``; a matched predicted block takes its
    ground-truth id, an unmatched one becomes ``pred:<id>`` -- so a predicted id
    that happens to equal a ground-truth id can never be credited by accident.
    """
    def pid(x: str) -> str:
        return f"gt:{mapping[x]}" if x in mapping else f"pred:{x}"

    gt_rels = [Relation(frozenset(f"gt:{x}" for x in r.labels),
                        frozenset(f"gt:{x}" for x in r.values)) for r in gt.relations]
    pred_rels = [Relation(frozenset(pid(x) for x in r.labels),
                          frozenset(pid(x) for x in r.values)) for r in pred.relations]
    return gt_rels, pred_rels


def _relation_scores(gt_rels: list[Relation], pred_rels: list[Relation]) -> tuple[float, float]:
    G, P = len(gt_rels), len(pred_rels)
    if G + P == 0:
        return 1.0, 1.0
    total = 0.0
    if G and P:
        sim = np.array([[relation_similarity(g, p) for p in pred_rels] for g in gt_rels])
        rows, cols = linear_sum_assignment(sim, maximize=True)
        total = float(sim[rows, cols].sum())
    # exact F1 counts identical relations directly (multiset intersection) rather
    # than reading them off the R pairing, so it never depends on how the
    # assignment breaks ties between equally similar relations.
    n_exact = sum((Counter(gt_rels) & Counter(pred_rels)).values())
    return 2.0 * total / (G + P), 2.0 * n_exact / (G + P)


def _detection(gt: Document, pred: Document, mapping: dict[str, str]) -> float:
    n = len(gt.blocks) + len(pred.blocks)
    return 1.0 if n == 0 else 2.0 * len(mapping) / n


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# letters with a stroke or bar, and the dotless i: one code point each, no
# decomposition to strip
_STROKES = str.maketrans("ØøŁłĐđĦħŦŧƗɨƵƶǤǥɃƀı", "OoLlDdHhTtIiZzGgBbi")


def _nodiac(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    bare = "".join(c for c in decomposed if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", bare.translate(_STROKES))


READING_FORMS = {"raw": None, "nfc": _nfc, "nfc_nodiac": _nodiac}


def _reading(gt: Document, pred: Document, mapping: dict[str, str], form: str = "raw") -> float:
    norm = READING_FORMS[form]
    if not gt.blocks:
        return 1.0
    pred_text = {b.id: b.text for b in pred.blocks}
    gt_to_pred = {g: p for p, g in mapping.items()}
    neds = []
    for b in gt.blocks:
        p = gt_to_pred.get(b.id)
        ptext = pred_text.get(p) if p is not None else None
        if ptext is None:
            neds.append(1.0)
            continue
        gtext = b.text or ""
        if norm is not None:
            ptext, gtext = norm(ptext), norm(gtext)
        longest = max(len(ptext), len(gtext))
        neds.append(0.0 if longest == 0 else Levenshtein.distance(ptext, gtext) / longest)
    return 1.0 - mean(neds)


def score_document(gt: Document, pred: Document) -> dict[str, float]:
    """All metrics for one document."""
    scored = ignore_unannotated(gt, pred)
    mapping = match_blocks(gt.blocks, scored.blocks)
    # relations keep their unannotated blocks, which map to ids no GT relation has
    gt_rels, pred_rels = _namespaced(gt, Document(pred.doc_id, pred.blocks, scored.relations),
                                     mapping)
    rs, exact = _relation_scores(gt_rels, pred_rels)
    return {"R": rs, "exact_f1": exact,
            "detection": _detection(gt, scored, mapping),
            "reading": _reading(gt, scored, mapping),
            "reading_nfc": _reading(gt, scored, mapping, "nfc"),
            "reading_nfc_nodiac": _reading(gt, scored, mapping, "nfc_nodiac")}


# --------------------------------------------------------------------------- #
# step 4 -- per-template averaging
# --------------------------------------------------------------------------- #
@dataclass
class DocResult:
    doc_id: str
    template: str
    status: str            # "ok" | "missing" | "invalid"
    scores: dict[str, float]
    error: str | None = None


def aggregate(results: Iterable[DocResult]) -> dict:
    by_template: dict[str, list[DocResult]] = defaultdict(list)
    for r in results:
        by_template[r.template].append(r)
    per_template = {
        t: {**{m: mean(r.scores[m] for r in docs) for m in METRICS}, "n_docs": len(docs)}
        for t, docs in sorted(by_template.items())
    }
    overall = ({m: mean(v[m] for v in per_template.values()) for m in METRICS}
               if per_template else {m: 0.0 for m in METRICS})
    # overall["R"] is the ranking score, unrounded
    return {"overall": overall, "per_template": per_template}


PUBLIC_METRICS = ("R", "detection", "reading", "reading_nfc", "reading_nfc_nodiac")


def public_summary(report: dict) -> dict[str, float]:
    """What the platform may return to a team: the overall metrics,
    to two decimals -- never per-template or per-document results."""
    return {m: round(report["overall"][m], DECIMALS) for m in PUBLIC_METRICS}


def validate_directory(pred_dir: str | Path, input_dir: str | Path | None = None,
                       only_with_gt: str | Path | None = None) -> dict[str, list[str]]:
    """Format check of an output folder.

    With ``input_dir``, every image under it (sub-folders included; with
    ``only_with_gt``, only those with a ground-truth file) must have a valid JSON
    file in ``pred_dir`` at the same relative path (``alb/positive/doc1.json``
    for ``alb/positive/doc1.png``), or, failing that, with the same file name at
    the top; otherwise every JSON file found is checked. Returns ``{"ok": [...],
    "missing": [...], "invalid": [...]}``, the invalid entries carrying the reason.
    """
    pred_dir = Path(pred_dir)
    if input_dir is not None:
        ids = sorted(document_images(input_dir, only_with_gt))
    else:
        ids = sorted(document_key(p, pred_dir) for p in pred_dir.rglob("*.json"))
    out: dict[str, list[str]] = {"ok": [], "missing": [], "invalid": []}
    for doc_id in ids:
        path = _find_prediction(pred_dir, Path(f"{doc_id}.json"))
        if not path.exists():
            out["missing"].append(doc_id)
            continue
        try:
            load_document(path)
            out["ok"].append(doc_id)
        except FormatError as exc:
            out["invalid"].append(f"{doc_id}: {exc}")
    return out


def _find_prediction(pred_dir: Path, rel_path: Path) -> Path:
    """Prediction for a ground-truth file: same relative path, else same file name."""
    nested = pred_dir / rel_path
    return nested if nested.exists() else pred_dir / rel_path.name


def score_directories(gt_dir: str | Path, pred_dir: str | Path) -> dict:
    """Score every ground-truth file under ``gt_dir`` against ``pred_dir``.

    Ground-truth files may sit in per-template sub-folders (the folder name is
    then the template unless the file has a ``template`` key). Predictions are
    paired by relative path, falling back to the file name. A missing or invalid
    prediction file counts as an empty prediction. Ground truth must be valid.
    """
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    gt_paths = sorted(gt_dir.rglob("*.json"))
    # a wrong path must not pass for a submission that scores 0
    if not gt_paths:
        raise FormatError(f"no ground-truth files (*.json) under {gt_dir}")
    if not pred_dir.is_dir():
        raise FormatError(f"prediction folder {pred_dir} does not exist")
    results: list[DocResult] = []
    used: set[Path] = set()
    for gt_path in gt_paths:
        rel_path = gt_path.relative_to(gt_dir)
        folder = rel_path.parts[0] if len(rel_path.parts) > 1 else None
        gt = load_document(gt_path, require_template=True, default_template=folder)
        doc_id = rel_path.with_suffix("").as_posix()
        pred_path = _find_prediction(pred_dir, rel_path)
        status, error = "ok", None
        if not pred_path.exists():
            pred, status = Document.empty(doc_id), "missing"
        else:
            used.add(pred_path.resolve())
            try:
                pred = load_document(pred_path)
            except FormatError as exc:
                pred, status, error = Document.empty(doc_id), "invalid", str(exc)
        results.append(DocResult(doc_id, gt.template, status, score_document(gt, pred), error))

    report = aggregate(results)
    report["counts"] = {
        "documents": len(results),
        "missing": sum(r.status == "missing" for r in results),
        "invalid": sum(r.status == "invalid" for r in results),
        "unmatched_prediction_files": sum(p.resolve() not in used
                                          for p in pred_dir.rglob("*.json")),
    }
    report["per_document"] = [
        {"doc_id": r.doc_id, "template": r.template, "status": r.status,
         **r.scores, **({"error": r.error} if r.error else {})}
        for r in results
    ]
    return report
