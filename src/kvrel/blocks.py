"""Block builder: OCR boxes + image -> blocks (one line, one role, one field).

OCR engines return boxes at their own granularity: dots.ocr returns layout
elements, so one box may hold a label and its value, two fields on one line, or
several lines in an order that differs from the image. The builder re-cuts every
box with two sources of evidence:

* the **image**: inside the box, ink rows give the text lines and the gaps
  between ink columns give the word spaces; every block is shrunk to its ink, so
  boxes come out tight like the ground truth;
* the **text**: the OCR text is split into phrases where a new block likely
  starts (after ``": "``, at a run of spaces, before a field number such as
  ``" 10. "``). Gaps wide enough to be a block boundary on their own always
  cut; narrower gaps cut only as many times as the text asks for.

Phrases are then assigned to the image segments in reading order, row by row
or column by column (the OCR uses either inside a box), whichever fits the
expected widths (characters x average character width) best.

Granularity-agnostic: a box that already is one block passes through unchanged
apart from the ink tightening. Without usable ink (blank or unreadable crop) a
box falls back to equal-height line splitting.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from kvrel.schema import BBox, Block, OcrBox


@dataclass(frozen=True)
class BlockParams:
    strong_gap: float = 0.8      # gap / row height that always separates blocks
    max_trials: int = 400        # cap on fit evaluations per box (else: widest gaps)
    weak_gap: float = 0.35       # smallest gap / row height that may separate blocks
    min_row: float = 0.45        # rows shorter than this x the tallest are marks, not text
    pad: int = 2                 # pixels added around the OCR box before looking for ink


# --------------------------------------------------------------------------- #
# text side
# --------------------------------------------------------------------------- #
# a boundary is the position where the next phrase starts
_BOUNDARY = re.compile(r"(?<=:)\s+(?=\S)"            # "Sex: F"
                       r"|\s{2,}(?=\S)"              # column gap kept by the OCR
                       r"|\s+(?=\d{1,2}[.)]\s+\S)")  # "... N.P.C. 10. Height"


def split_phrases(text: str) -> list[list[str]]:
    """OCR text -> lines -> phrases (candidate blocks), empty ones dropped."""
    lines = []
    for line in text.split("\n"):
        parts, start = [], 0
        for m in _BOUNDARY.finditer(line):
            parts.append(line[start:m.start()])
            start = m.end()
        parts.append(line[start:])
        parts = [p.strip() for p in parts if p.strip()]
        if parts:
            lines.append(parts)
    return lines


# --------------------------------------------------------------------------- #
# image side
# --------------------------------------------------------------------------- #
def _otsu(values: np.ndarray) -> int:
    hist = np.bincount(values.ravel(), minlength=256).astype(float)
    p = hist / max(hist.sum(), 1.0)
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1.0 - w), 1e-12)
    return int(np.argmax(between))


def ink_mask(gray: np.ndarray) -> np.ndarray | None:
    """Text pixels of a crop (dark on light, or light on dark), or None when the
    crop has no contrast to speak of."""
    if gray.size == 0 or int(gray.max()) - int(gray.min()) < 40:
        return None
    t = _otsu(gray)
    mask = gray <= t
    if mask.mean() > 0.5:                 # light text on a dark ground
        mask = ~mask
    return mask


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of the True runs."""
    if not flags.any():
        return []
    d = np.diff(np.concatenate(([0], flags.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def find_rows(mask: np.ndarray, p: BlockParams) -> list[tuple[int, int]]:
    """Text rows of a crop as [y0, y1). Short runs (accents, specks) join the
    nearest row when close to it; short runs on the crop border (a neighbour's
    ascenders or descenders) are dropped."""
    runs = _runs(mask.sum(axis=1) >= 2)
    if not runs:
        return []
    tallest = max(b - a for a, b in runs)
    rows = [list(r) for r in runs if r[1] - r[0] >= p.min_row * tallest]
    for a, b in runs:
        if b - a >= p.min_row * tallest or a == 0 or b == mask.shape[0]:
            continue
        near = min(rows, key=lambda r: min(abs(a - r[1]), abs(r[0] - b)))
        h = near[1] - near[0]
        if min(abs(a - near[1]), abs(near[0] - b)) <= 0.4 * h:
            near[0], near[1] = min(near[0], a), max(near[1], b)
    return sorted((a, b) for a, b in rows)


@dataclass
class _Segment:
    row: int
    y0: int
    y1: int
    words: list[tuple[int, int]]      # [x0, x1) ink column runs, merged characters

    @property
    def x0(self) -> int:
        return self.words[0][0]

    @property
    def x1(self) -> int:
        return self.words[-1][1]


def _row_words(mask: np.ndarray, y0: int, y1: int) -> list[tuple[int, int]]:
    cols = mask[y0:y1].any(axis=0)
    runs = _runs(cols)
    h = y1 - y0
    merged: list[list[int]] = []
    for a, b in runs:                  # glue characters: gaps well below a word space
        if merged and a - merged[-1][1] < 0.2 * h:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [tuple(w) for w in merged]


# --------------------------------------------------------------------------- #
# reconciliation and assignment
# --------------------------------------------------------------------------- #
def _cut(rows: list[tuple[int, int]], words_per_row: list[list[tuple[int, int]]],
         cuts: set[tuple[int, int]]) -> list[_Segment]:
    segs: list[_Segment] = []
    for r, ((y0, y1), words) in enumerate(zip(rows, words_per_row)):
        start = 0
        for i in range(1, len(words) + 1):
            if i == len(words) or (r, i) in cuts:
                segs.append(_Segment(r, y0, y1, list(words[start:i])))
                start = i
    return [s for s in segs if s.words]


def _segments(mask: np.ndarray, rows: list[tuple[int, int]], lines: list[list[str]],
              p: BlockParams) -> list[_Segment]:
    """Cut rows into segments: strong gaps always; then, while the text asks for
    more blocks, the weak gap whose cut lets the phrases fit the segments best."""
    words_per_row = [_row_words(mask, y0, y1) for y0, y1 in rows]
    cuts: set[tuple[int, int]] = set()
    weak: list[tuple[int, int]] = []
    for r, ((y0, y1), words) in enumerate(zip(rows, words_per_row)):
        h = y1 - y0
        for i in range(1, len(words)):
            g = (words[i][0] - words[i - 1][1]) / h
            if g >= p.strong_gap:
                cuts.add((r, i))
            elif g >= p.weak_gap:
                weak.append((r, i))
    n_phrases = sum(len(ph) for ph in lines)
    segs = _cut(rows, words_per_row, cuts)
    # trying every weak gap for every missing cut grows with the cube of the
    # phrase count; for big boxes (tables, long multi-column cells) take the
    # widest weak gaps instead, which is cheap and almost always right there
    if (n_phrases - len(segs)) * len(weak) > p.max_trials:
        def width(c):
            r, i = c
            w = words_per_row[r]
            return (w[i][0] - w[i - 1][1]) / max(rows[r][1] - rows[r][0], 1)

        weak.sort(key=width, reverse=True)
        need = max(0, n_phrases - len(segs))
        cuts.update(weak[:need])
        return _cut(rows, words_per_row, cuts)
    while len(segs) < n_phrases and weak:
        best = None
        for cand in weak:
            trial = _cut(rows, words_per_row, cuts | {cand})
            phrases = _merge_phrases(lines, len(trial))
            if len(phrases) != len(trial):
                continue
            cost = _assign(phrases, trial, p)[1]
            if best is None or cost < best[0]:
                best = (cost, cand, trial)
        if best is None:
            break
        _, cand, segs = best
        cuts.add(cand)
        weak.remove(cand)
    return segs


def _merge_closest(segs: list[_Segment]) -> bool:
    """Merge the two closest same-row neighbours; False if no pair exists."""
    best = None
    for k in range(len(segs) - 1):
        a, b = segs[k], segs[k + 1]
        if a.row == b.row:
            g = (b.x0 - a.x1) / max(a.y1 - a.y0, 1)
            if best is None or g < best[0]:
                best = (g, k)
    if best is None:
        return False
    k = best[1]
    segs[k] = _Segment(segs[k].row, segs[k].y0, segs[k].y1, segs[k].words + segs[k + 1].words)
    del segs[k + 1]
    return True


def _merge_phrases(lines: list[list[str]], target: int) -> list[str]:
    """Join phrases (shortest adjacent pair on one line first, then whole lines)
    until there are ``target`` of them."""
    lines = [list(ph) for ph in lines]
    while sum(len(ph) for ph in lines) > max(target, 1):
        best = None
        for li, ph in enumerate(lines):
            for k in range(len(ph) - 1):
                n = len(ph[k]) + len(ph[k + 1])
                if best is None or n < best[0]:
                    best = (n, li, k)
        if best is not None:
            _, li, k = best
            lines[li][k:k + 2] = [lines[li][k] + " " + lines[li][k + 1]]
        else:                                   # one phrase per line: join two lines
            lines[0:2] = [[lines[0][0] + " " + lines[1][0]]]
    return [x for ph in lines for x in ph]


def _column_major(segs: list[_Segment]) -> list[int]:
    """Segment indices column by column: segments that overlap horizontally
    share a column; columns left to right, rows top to bottom inside each."""
    cols: list[list[int]] = []
    spans: list[list[int]] = []
    for k in sorted(range(len(segs)), key=lambda k: segs[k].x0):
        s = segs[k]
        for c, span in enumerate(spans):
            if s.x0 < span[1] and s.x1 > span[0]:
                cols[c].append(k)
                span[0], span[1] = min(span[0], s.x0), max(span[1], s.x1)
                break
        else:
            cols.append([k])
            spans.append([s.x0, s.x1])
    order = sorted(range(len(cols)), key=lambda c: spans[c][0])
    return [k for c in order for k in sorted(cols[c], key=lambda k: (segs[k].row, segs[k].x0))]


def _assign(phrases: list[str], segs: list[_Segment],
            p: BlockParams) -> tuple[list[int], float]:
    """Phrase index for each segment (same count), and the cost of the fit.

    The OCR lists a box's text either row by row or column by column; both
    orders are tried and the one whose phrase widths (characters x average
    character width) fit the segment widths best wins.
    """
    n = len(segs)
    if n == 1:
        return [0], 0.0
    chars = np.array([max(len(t), 1) for t in phrases], dtype=float)
    widths = np.array([s.x1 - s.x0 for s in segs], dtype=float)
    cw = widths.sum() / chars.sum()
    expected = np.maximum(chars * cw, 1.0)
    best = None
    for order in (list(range(n)), _column_major(segs)):     # segments are row-major
        cost = float(np.abs(np.log(expected / np.maximum(widths[order], 1.0))).sum())
        if best is None or cost < best[1] - 1e-9:
            out = [0] * n
            for k, seg in enumerate(order):
                out[seg] = k
            best = (out, cost)
    return best


def _tight(mask: np.ndarray, seg: _Segment) -> tuple[int, int, int, int]:
    """Ink extent of a segment inside its row band: x0, y0, x1, y1 (crop px)."""
    sub = mask[seg.y0:seg.y1, seg.x0:seg.x1]
    ys = np.flatnonzero(sub.any(axis=1))
    return seg.x0, seg.y0 + int(ys[0]), seg.x1, seg.y0 + int(ys[-1]) + 1


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #
def _equal_lines(box: OcrBox, lines: list[str]) -> list[tuple[BBox, str]]:
    x, y, w, h = box.box
    lh = h / len(lines)
    return [((x, y + i * lh, w, lh), t) for i, t in enumerate(lines)]


def split_box(box: OcrBox, gray: np.ndarray | None,
              p: BlockParams = BlockParams()) -> list[tuple[BBox, str]]:
    """One OCR box -> (bbox, text) pieces, one per block."""
    lines = split_phrases(box.text)
    if not lines:
        return []
    flat_lines = [" ".join(ph) for ph in lines]
    if gray is None:
        return _equal_lines(box, flat_lines)
    H, W = gray.shape
    x, y, w, h = box.box
    X0, Y0 = max(0, int(math.floor(x)) - p.pad), max(0, int(math.floor(y)) - p.pad)
    X1, Y1 = min(W, int(math.ceil(x + w)) + p.pad), min(H, int(math.ceil(y + h)) + p.pad)
    mask = ink_mask(gray[Y0:Y1, X0:X1])
    rows = find_rows(mask, p) if mask is not None else []
    if not rows:
        return _equal_lines(box, flat_lines)

    n_phrases = sum(len(ph) for ph in lines)
    segs = _segments(mask, rows, lines, p)
    while len(segs) > n_phrases and _merge_closest(segs):
        pass
    phrases = _merge_phrases(lines, len(segs)) if n_phrases > len(segs) else \
        [x for ph in lines for x in ph]
    if len(segs) > len(phrases):
        # more ink rows than text (unread text, stamps, noise): keep the
        # segments that best fit the phrases, drop the rest
        keep = sorted(range(len(segs)), key=lambda k: -(segs[k].x1 - segs[k].x0))[:len(phrases)]
        segs = [segs[k] for k in sorted(keep)]
    order, _ = _assign(phrases, segs, p)
    out = []
    for seg, k in zip(segs, order):
        sx0, sy0, sx1, sy1 = _tight(mask, seg)
        out.append(((float(X0 + sx0), float(Y0 + sy0), float(sx1 - sx0), float(sy1 - sy0)),
                    phrases[k]))
    return out


def build_blocks(boxes: list[OcrBox], gray: np.ndarray | None,
                 p: BlockParams = BlockParams()) -> list[Block]:
    """All OCR boxes of a document -> blocks with ids 1, 2, 3, ... in OCR order."""
    blocks: list[Block] = []
    for box in boxes:
        for bbox, text in split_box(box, gray, p):
            blocks.append(Block(id=str(len(blocks) + 1),
                                bbox=tuple(round(v, 1) for v in bbox), text=text))
    return blocks


def load_gray(path) -> np.ndarray | None:
    """Grayscale image as uint8, or None if it cannot be read."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return gray_of(im)
    except Exception:
        return None


def gray_of(image) -> np.ndarray:
    """Grayscale uint8 array of a PIL image."""
    return np.asarray(image.convert("L"), dtype=np.uint8)
