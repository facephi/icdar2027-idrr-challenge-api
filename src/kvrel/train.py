"""Training and simple tuning of the relation model.

Training data are ground-truth documents (competition layout, one folder per
template). The model is trained on the blocks it will see at prediction time:
with ``ocr_dir`` and ``images_dir``, blocks come from the block builder run on
the OCR output and are aligned to the ground truth (the scorer's IoU matching),
which also teaches the model to leave furniture text alone; without them it
trains on the ground-truth blocks themselves.

Tuning is cross-validation with whole templates held out (documents, when there
is a single template), on the competition metric R: a small XGBoost grid and the
two assembly thresholds. The final model is then fit on everything.
"""
from __future__ import annotations

import itertools
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from kvrel.blocks import BlockParams, build_blocks, load_gray
from kvrel.io import document_key, list_images, load_document, pair_documents
from kvrel.ocr import load_ocr
from kvrel.relations import (FEATURE_NAMES, Head, Lexicon, RelationModel, assemble,
                             candidate_pairs, doc_view, pair_features, pair_targets)
from kvrel.schema import Block, Document, Relation
from kvrel.scoring import match_blocks, score_document

LEX_A = FEATURE_NAMES.index("a_lexicon")
LEX_B = FEATURE_NAMES.index("b_lexicon")

GRID = [{"max_depth": d, "n_estimators": n} for d, n in itertools.product((4, 6), (200, 400))]
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def _rank(x: dict) -> tuple:
    """Best R first; among ties, thresholds nearest 0.5 (less fit to the folds)."""
    return (round(x["R"], 6), -abs(x["t_link"] - 0.5) - abs(x["t_cont"] - 0.5))


def _log(msg: str) -> None:
    print(f"[kvrel train] {msg}", file=sys.stderr, flush=True)


@dataclass
class Sample:
    doc_id: str
    template: str
    gt: Document                     # for scoring
    blocks: list[Block]              # what the model sees
    labels: list[str]                # ground-truth label texts (lexicon source)
    pairs: np.ndarray                # k x 2 block indices
    X: np.ndarray                    # k x features (lexicon columns filled per fold)
    y_link: np.ndarray
    y_cont: np.ndarray


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def _transfer(gt: Document, blocks: list[Block]) -> list[Relation]:
    """Ground-truth relations expressed on predicted blocks (IoU matching)."""
    to_pred = {g: p for p, g in match_blocks(gt.blocks, blocks).items()}
    out = []
    for r in gt.relations:
        L = frozenset(to_pred[x] for x in r.labels if x in to_pred)
        V = frozenset(to_pred[x] for x in r.values if x in to_pred)
        if L and V:
            out.append(Relation(L, V))
    return out


def load_samples(gt_dir: str | Path, ocr_dir: str | Path | None = None,
                 images_dir: str | Path | None = None,
                 block_params: BlockParams = BlockParams()) -> list[Sample]:
    gt_dir = Path(gt_dir)
    gt_paths = sorted(gt_dir.rglob("*.json"))
    keys = [document_key(p, gt_dir) for p in gt_paths]
    # each document's OCR file and image: the same path below their own roots
    ocr_files = pair_documents(keys, Path(ocr_dir).rglob("*.json"), ocr_dir,
                               "OCR files") if ocr_dir else {}
    images = pair_documents(keys, list_images(images_dir, recursive=True), images_dir,
                            "images") if images_dir else {}
    samples, missing, no_image = [], 0, []
    for path in gt_paths:
        key = document_key(path, gt_dir)
        rel = path.relative_to(gt_dir)
        folder = rel.parts[0] if len(rel.parts) > 1 else None
        gt = load_document(path, require_template=True, default_template=folder)
        labels = [b.text for r in gt.relations for b in gt.blocks
                  if b.id in r.labels and b.text]
        if ocr_dir is not None:
            ocr_path = ocr_files.get(key)
            if ocr_path is None:
                missing += 1
                continue
            _, _, boxes = load_ocr(ocr_path)
            img = images.get(key)
            gray = load_gray(img) if img else None
            if gray is None:
                no_image.append(key)
            blocks = build_blocks(boxes, gray, block_params)
            relations = _transfer(gt, blocks)
        else:
            blocks, relations = gt.blocks, gt.relations
        v = doc_view(blocks, Lexicon())
        pairs = candidate_pairs(v)
        X = np.array([pair_features(v, i, j) for i, j in pairs], dtype=np.float32)
        X = X.reshape(len(pairs), len(FEATURE_NAMES))
        y_link, y_cont = pair_targets(blocks, relations, pairs)
        samples.append(Sample(key, gt.template, gt, blocks, labels,
                              np.array(pairs, dtype=np.int32).reshape(-1, 2), X, y_link, y_cont))
    if missing:
        _log(f"{missing} ground-truth documents have no OCR file and were skipped")
    if no_image:
        # blocks would come from the OCR boxes alone, unlike at prediction time
        raise ValueError(f"{len(no_image)} documents have OCR but no readable image "
                         f"(e.g. {no_image[:3]}); pass the folder the OCR was run on")
    return samples


def _with_lexicon(s: Sample, lexicon: Lexicon, cache: dict) -> np.ndarray:
    """The sample's features with the lexicon columns for this lexicon."""
    scores = []
    for b in s.blocks:
        key = b.text or ""
        if key not in cache:
            cache[key] = lexicon.score(key)
        scores.append(cache[key])
    scores = np.array(scores, dtype=np.float32)
    X = s.X.copy()
    if len(s.pairs):
        X[:, LEX_A] = scores[s.pairs[:, 0]]
        X[:, LEX_B] = scores[s.pairs[:, 1]]
    return X


def _lexicons(train: list[Sample]) -> tuple[dict[str, Lexicon], Lexicon]:
    """Per-template lexicons that leave the template out, and the full one."""
    by_t: dict[str, list[str]] = defaultdict(list)
    for s in train:
        by_t[s.template].extend(s.labels)
    full = Lexicon([t for ts in by_t.values() for t in ts])
    loto = {t: Lexicon([x for u, ts in by_t.items() if u != t for x in ts]) for t in by_t}
    return loto, full


# --------------------------------------------------------------------------- #
# fit / predict
# --------------------------------------------------------------------------- #
def fit(train: list[Sample], params: dict) -> RelationModel:
    loto, full = _lexicons(train)
    caches: dict[str, dict] = defaultdict(dict)
    X = np.concatenate([_with_lexicon(s, loto[s.template], caches[s.template]) for s in train])
    y_link = np.concatenate([s.y_link for s in train])
    y_cont = np.concatenate([s.y_cont for s in train])
    return RelationModel(Head.fit(X, y_link, **params), Head.fit(X, y_cont, **params), full,
                         info={"xgb_params": params})


def _probabilities(model: RelationModel, s: Sample, cache: dict):
    X = _with_lexicon(s, model.lexicon, cache)
    if not len(X):
        return np.zeros(0), np.zeros(0)
    return model.link.proba(X), model.cont.proba(X)


def _score(s: Sample, p_link, p_cont, t_link: float, t_cont: float) -> float:
    pairs = [tuple(p) for p in s.pairs]
    rels = assemble(len(s.blocks), pairs, p_link, p_cont, t_link, t_cont)
    pred = Document(s.doc_id, s.blocks,
                    [Relation(frozenset(s.blocks[i].id for i in L),
                              frozenset(s.blocks[j].id for j in V)) for L, V in rels])
    return score_document(s.gt, pred)["R"]


def _template_mean(scores: list[tuple[str, float]]) -> float:
    by_t: dict[str, list[float]] = defaultdict(list)
    for t, v in scores:
        by_t[t].append(v)
    return mean(mean(v) for v in by_t.values())


# --------------------------------------------------------------------------- #
# tuning
# --------------------------------------------------------------------------- #
def folds_for(samples: list[Sample], n_folds: int) -> tuple[list[list[int]], str]:
    """Index folds with whole templates held out; by document if one template."""
    if n_folds < 2:
        raise ValueError("cross-validation needs at least 2 folds")
    templates = sorted({s.template for s in samples})
    if len(templates) >= 2:
        k = min(n_folds, len(templates))
        groups = {t: i % k for i, t in enumerate(templates)}
        folds = [[i for i, s in enumerate(samples) if groups[s.template] == f] for f in range(k)]
        return folds, f"{k} folds, templates held out"
    k = min(n_folds, len(samples))
    folds = [list(range(f, len(samples), k)) for f in range(k)]
    return folds, (f"{k} folds by document (only one template: the scores say nothing "
                   "about unseen templates)")


def tune(samples: list[Sample], n_folds: int = 5, grid=GRID,
         thresholds=THRESHOLDS) -> dict:
    folds, how = folds_for(samples, n_folds)
    _log(f"cross-validation: {how}")
    results = []
    for params in grid:
        t0 = time.perf_counter()
        # held-out probabilities for every sample
        probs: dict[int, tuple] = {}
        for held in folds:
            held_set = set(held)
            model = fit([s for i, s in enumerate(samples) if i not in held_set], params)
            cache: dict = {}
            for i in held:
                probs[i] = _probabilities(model, samples[i], cache)
        for t_link, t_cont in itertools.product(thresholds, thresholds):
            r = _template_mean([(samples[i].template, _score(samples[i], *probs[i], t_link, t_cont))
                                for i in range(len(samples))])
            results.append({"params": params, "t_link": t_link, "t_cont": t_cont, "R": r})
        best_here = max((x for x in results if x["params"] == params), key=_rank)
        _log(f"{params}: best R {best_here['R']:.4f} at t_link {best_here['t_link']}, "
             f"t_cont {best_here['t_cont']} ({time.perf_counter() - t0:.0f} s)")
    best = max(results, key=_rank)
    return {"best": best, "folds": how, "results": results}


def train(gt_dir, out_dir, *, ocr_dir=None, images_dir=None, n_folds: int = 5,
          quick: bool = False) -> dict:
    t0 = time.perf_counter()
    samples = load_samples(gt_dir, ocr_dir, images_dir)
    templates = sorted({s.template for s in samples})
    _log(f"{len(samples)} documents, {len(templates)} templates, "
         f"{sum(len(s.pairs) for s in samples)} candidate pairs "
         f"({time.perf_counter() - t0:.0f} s)")
    if not samples:
        raise ValueError("no training documents")
    grid = GRID[:1] if quick else GRID
    if len(samples) < 2:
        _log("one document: no cross-validation, default setting and thresholds")
        report = {"best": {"params": grid[0], "t_link": 0.5, "t_cont": 0.5, "R": float("nan")},
                  "folds": "none (one document)", "results": []}
    else:
        report = tune(samples, n_folds, grid=grid)
    best = report["best"]
    model = fit(samples, best["params"])
    model.t_link, model.t_cont = best["t_link"], best["t_cont"]
    import xgboost

    model.info.update({"cv_R": best["R"], "cv": report["folds"], "templates": len(templates),
                       "documents": len(samples), "blocks": "ocr" if ocr_dir else "gt",
                       "xgboost": xgboost.__version__})
    model.save(out_dir)
    _log(f"saved {out_dir}: CV R {best['R']:.4f} ({time.perf_counter() - t0:.0f} s total)")
    return report
