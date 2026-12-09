"""Relation model: blocks -> key:value relations.

Two XGBoost binary classifiers score pairs of nearby blocks:

* **link** (ordered pair a -> b): a is a label and b a value of the same relation;
* **continuation** (unordered pair): a and b are on the same side of the same
  relation (two label lines, or two value lines).

Assembly: continuation edges above a threshold join blocks into groups
(union-find); the link score between two groups is the best link score between
their members; groups are then paired greedily, best link first, each group used
at most once. Each pair is one relation (labels = first group, values = second).

Features are template-agnostic: relative geometry in units of the text height,
how many blocks lie between the two, alignment, character classes, punctuation
cues (a trailing colon, a field number), and the similarity of each block's text
to the label texts seen in training (the *lexicon*). During training the lexicon
of a document leaves out its own template, so the model learns how much to
trust a lexicon match on a template it has never seen.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kvrel.schema import Block, Relation

NEIGHBOURS = 10          # candidate partners per block (nearest by box distance)
DIRECTIONAL = 2          # plus the nearest on the same row to the right / in the column below


# --------------------------------------------------------------------------- #
# lexicon of label texts
# --------------------------------------------------------------------------- #
_NUMBERING = re.compile(r"^\s*\d{1,2}\s*[.)]\s*")


def normalize_label(text: str) -> str:
    """Comparable form of a label: no field number, accents, case or punctuation."""
    t = _NUMBERING.sub("", text or "")
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^\w\s/]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def label_parts(text: str) -> list[str]:
    """The label and, for bilingual labels like "Επώνυμο/Surname", each half."""
    n = normalize_label(text)
    parts = [n] + [p.strip() for p in n.split("/") if p.strip()]
    return [p for p in dict.fromkeys(parts) if p]


class Lexicon:
    def __init__(self, labels=()):
        self.entries = sorted({p for t in labels for p in label_parts(t)})

    def score(self, text: str | None) -> float:
        """Best fuzzy similarity (0..1) of the text, or one of its halves, to an entry."""
        if not self.entries or not text:
            return 0.0
        from rapidfuzz import fuzz, process

        best = 0.0
        for part in label_parts(text):
            hit = process.extractOne(part, self.entries, scorer=fuzz.ratio)
            if hit:
                best = max(best, hit[1] / 100.0)
        return best


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
_DATE = re.compile(r"\d{1,4}[\s./-]+(\d{1,2}|[^\W\d_]{3,})[\s./-]+\d{2,4}")
_FIELD_NO = re.compile(r"^\s*\d{1,2}\s*[.)]\s*\D")


def _text_features(text: str | None, lex: float) -> list[float]:
    t = (text or "").strip()
    n = max(len(t), 1)
    letters = [c for c in t if c.isalpha()]
    return [
        len(t), len(t.split()),
        sum(c.isdigit() for c in t) / n,
        sum(c.isalpha() for c in t) / n,
        (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        sum(not c.isalnum() and not c.isspace() for c in t) / n,
        float(t.endswith(":")),
        float(":" in t[:-1]),
        float(bool(_FIELD_NO.match(t))),
        float("/" in t),
        float(bool(_DATE.search(t))),
        lex,
    ]


TEXT_NAMES = ["len", "words", "digits", "alpha", "upper", "punct", "colon_end",
              "colon_in", "field_no", "slash", "date", "lexicon"]
GEOM_NAMES = ["dx_gap", "dy_gap", "dcx", "dcy", "dx0", "dx1", "dy0", "xov", "yov",
              "h_ratio", "w_ratio", "ha", "hb", "between", "b_right_of_a", "b_below_a",
              "rank_ab", "rank_ba"]
FEATURE_NAMES = (GEOM_NAMES + [f"a_{n}" for n in TEXT_NAMES] + [f"b_{n}" for n in TEXT_NAMES])


def _box(b: Block):
    x, y, w, h = b.bbox
    return x, y, x + w, y + h


def _gap(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    dx = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    dy = max(0.0, max(ay0, by0) - min(ay1, by1))
    return float(np.hypot(dx, dy))


@dataclass
class DocView:
    """Precomputed per-document data for pair features."""
    blocks: list[Block]
    boxes: np.ndarray                       # n x 4 (x0, y0, x1, y1)
    unit: float                             # median block height
    text_feats: list[list[float]]
    neighbours: list[list[int]]             # candidate partners by distance
    rank: dict[tuple[int, int], int] = field(default_factory=dict)


def doc_view(blocks: list[Block], lexicon: Lexicon) -> DocView:
    boxes = np.array([_box(b) for b in blocks], dtype=float).reshape(-1, 4)
    heights = boxes[:, 3] - boxes[:, 1]
    unit = float(np.median(heights)) if len(blocks) else 1.0
    unit = max(unit, 1.0)
    neighbours, rank = [], {}
    for i in range(len(blocks)):
        d = [(_gap(boxes[i], boxes[j]), j) for j in range(len(blocks)) if j != i]
        d.sort()
        near = [j for _, j in d[:NEIGHBOURS]]
        for r, j in enumerate(near):
            rank[(i, j)] = r
        # a value can sit far to the right of its label (or below it) with many
        # closer blocks around: keep the nearest in those directions too
        a = boxes[i]
        right = [(boxes[j][0] - a[2], j) for _, j in d
                 if boxes[j][0] >= a[2] - 0.5 * unit
                 and min(a[3], boxes[j][3]) - max(a[1], boxes[j][1]) > 0.3 * unit]
        below = [(boxes[j][1] - a[3], j) for _, j in d
                 if boxes[j][1] >= a[3] - 0.3 * unit
                 and min(a[2], boxes[j][2]) - max(a[0], boxes[j][0]) > 0]
        extra = [j for _, j in sorted(right)[:DIRECTIONAL]] + [j for _, j in sorted(below)[:DIRECTIONAL]]
        neighbours.append(list(dict.fromkeys(near + extra)))
    feats = [_text_features(b.text, lexicon.score(b.text)) for b in blocks]
    return DocView(blocks, boxes, unit, feats, neighbours, rank)


def _between(v: DocView, i: int, j: int) -> int:
    """Blocks whose centre lies in the rectangle spanned by blocks i and j."""
    a, b = v.boxes[i], v.boxes[j]
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[2], b[2]), max(a[3], b[3])
    cx = (v.boxes[:, 0] + v.boxes[:, 2]) / 2
    cy = (v.boxes[:, 1] + v.boxes[:, 3]) / 2
    inside = (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)
    inside[[i, j]] = False
    return int(inside.sum())


def pair_features(v: DocView, i: int, j: int) -> list[float]:
    a, b, u = v.boxes[i], v.boxes[j], v.unit
    ha, hb = a[3] - a[1], b[3] - b[1]
    wa, wb = a[2] - a[0], b[2] - b[0]
    xov = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(min(wa, wb), 1.0)
    yov = max(0.0, min(a[3], b[3]) - max(a[1], b[1])) / max(min(ha, hb), 1.0)
    geom = [
        (b[0] - a[2]) / u, (b[1] - a[3]) / u,
        ((b[0] + b[2]) - (a[0] + a[2])) / (2 * u), ((b[1] + b[3]) - (a[1] + a[3])) / (2 * u),
        (b[0] - a[0]) / u, (b[2] - a[2]) / u, (b[1] - a[1]) / u,
        xov, yov,
        hb / max(ha, 1.0), wb / max(wa, 1.0), ha / u, hb / u,
        _between(v, i, j),
        float(b[0] >= a[2] - 0.5 * u and yov > 0.3),
        float(b[1] >= a[3] - 0.3 * u),
        v.rank.get((i, j), NEIGHBOURS), v.rank.get((j, i), NEIGHBOURS),
    ]
    return geom + v.text_feats[i] + v.text_feats[j]


def candidate_pairs(v: DocView) -> list[tuple[int, int]]:
    """Ordered pairs (i, j) with j among i's neighbours or i among j's."""
    pairs = set()
    for i, near in enumerate(v.neighbours):
        for j in near:
            pairs.add((i, j))
            pairs.add((j, i))
    return sorted(pairs)


# --------------------------------------------------------------------------- #
# training targets
# --------------------------------------------------------------------------- #
def pair_targets(blocks: list[Block], relations: list[Relation],
                 pairs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """link[i->j] and continuation[i,j] targets for the given block pairs."""
    idx = {b.id: k for k, b in enumerate(blocks)}
    link, cont = set(), set()
    for r in relations:
        L = [idx[x] for x in r.labels if x in idx]
        V = [idx[x] for x in r.values if x in idx]
        link.update((a, b) for a in L for b in V)
        for side in (L, V):
            cont.update((a, b) for a in side for b in side if a != b)
    return (np.array([p in link for p in pairs], dtype=np.int8),
            np.array([p in cont for p in pairs], dtype=np.int8))


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def assemble(n: int, pairs: list[tuple[int, int]], p_link: np.ndarray, p_cont: np.ndarray,
             t_link: float, t_cont: float) -> list[tuple[list[int], list[int]]]:
    """Pair scores -> relations as (label indices, value indices)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # continuation is symmetric: average both directions
    cont: dict[tuple[int, int], list[float]] = {}
    for (i, j), s in zip(pairs, p_cont):
        cont.setdefault((min(i, j), max(i, j)), []).append(float(s))
    for (i, j), ss in cont.items():
        if np.mean(ss) >= t_cont:
            parent[find(i)] = find(j)

    group_link: dict[tuple[int, int], float] = {}
    for (i, j), s in zip(pairs, p_link):
        gi, gj = find(i), find(j)
        if gi != gj:
            group_link[(gi, gj)] = max(group_link.get((gi, gj), 0.0), float(s))

    members: dict[int, list[int]] = {}
    for k in range(n):
        members.setdefault(find(k), []).append(k)

    used, out = set(), []
    for (gi, gj), s in sorted(group_link.items(), key=lambda kv: -kv[1]):
        if s < t_link:
            break
        if gi in used or gj in used:
            continue
        used.update((gi, gj))
        out.append((members[gi], members[gj]))
    return out


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
class Head:
    """One binary XGBoost classifier (native API, no scikit-learn needed)."""

    def __init__(self, booster=None):
        self.booster = booster

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, *, max_depth: int = 6,
            n_estimators: int = 200, learning_rate: float = 0.1, seed: int = 0) -> "Head":
        import xgboost as xgb

        params = {"objective": "binary:logistic", "eval_metric": "logloss",
                  "tree_method": "hist", "max_depth": max_depth, "eta": learning_rate,
                  "subsample": 0.9, "colsample_bytree": 0.9, "seed": seed, "verbosity": 0}
        dtrain = xgb.DMatrix(X, label=y, feature_names=FEATURE_NAMES)
        return cls(xgb.train(params, dtrain, num_boost_round=n_estimators))

    def proba(self, X: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        if not len(X):
            return np.zeros(0)
        return self.booster.predict(xgb.DMatrix(X, feature_names=FEATURE_NAMES))

    def save(self, path: Path) -> None:
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "Head":
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(path))
        return cls(booster)


@dataclass
class RelationModel:
    link: Head
    cont: Head
    lexicon: Lexicon
    t_link: float = 0.5
    t_cont: float = 0.5
    info: dict = field(default_factory=dict)

    def predict(self, blocks: list[Block]) -> list[Relation]:
        if len(blocks) < 2:
            return []
        v = doc_view(blocks, self.lexicon)
        pairs = candidate_pairs(v)
        X = np.array([pair_features(v, i, j) for i, j in pairs], dtype=np.float32)
        p_link = self.link.proba(X)
        p_cont = self.cont.proba(X)
        rels = assemble(len(blocks), pairs, p_link, p_cont, self.t_link, self.t_cont)
        return [Relation(frozenset(blocks[i].id for i in L), frozenset(blocks[j].id for j in V))
                for L, V in rels]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.link.save(folder / "link.json")
        self.cont.save(folder / "cont.json")
        meta = {"t_link": self.t_link, "t_cont": self.t_cont, "features": FEATURE_NAMES,
                "neighbours": NEIGHBOURS, "directional": DIRECTIONAL, "lexicon": self.lexicon.entries, **self.info}
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "RelationModel":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta.get("features") != FEATURE_NAMES:
            raise ValueError(f"{folder}: model was trained with a different feature set")
        link, cont = Head.load(folder / "link.json"), Head.load(folder / "cont.json")
        lex = Lexicon()
        lex.entries = list(meta.get("lexicon", []))
        info = {k: v for k, v in meta.items()
                if k not in ("t_link", "t_cont", "features", "neighbours", "directional",
                             "lexicon")}
        return cls(link, cont, lex, meta["t_link"], meta["t_cont"], info)
