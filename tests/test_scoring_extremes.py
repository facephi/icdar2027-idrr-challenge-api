"""Scorer under extreme and hostile input: whatever a submission answers, the
scorer must finish, count a broken answer as an invalid (empty) prediction, keep
every metric in [0, 1], and not depend on ids or on the order of blocks and
relations."""
import json
import random
import time

import pytest

from kvrel.cli import main
from kvrel.io import FormatError, load_document
from kvrel.schema import Block, Document, Relation
from kvrel.scoring import METRICS, score_directories, score_document

BLOCKS = '[{"id": 1, "box": [0, 0, 10, 10]}, {"id": 2, "box": [0, 20, 10, 10]}]'

# answers the worker can write: json.dumps keeps NaN, Infinity and huge integers
HOSTILE = {
    "huge integer in a box": '{"blocks": [{"id": 1, "box": [' + "9" * 400 + ', 0, 1, 1]}]}',
    "integer too long to read": '{"blocks": [{"id": ' + "1" * 5000 + ', "box": [0, 0, 1, 1]}]}',
    "NaN in a box": '{"blocks": [{"id": 1, "box": [NaN, 0, 1, 1]}]}',
    "Infinity in a box": '{"blocks": [{"id": 1, "box": [0, 0, Infinity, 1]}]}',
    "-Infinity in a box": '{"blocks": [{"id": 1, "box": [-Infinity, 0, 1, 1]}]}',
    "1e400 in a box": '{"blocks": [{"id": 1, "box": [0, 0, 1e400, 1]}]}',
    "nesting too deep": "[" * 100_000 + "]" * 100_000,
    "boolean id in a relation":
        '{"blocks": [{"id": "True", "box": [0, 0, 1, 1]}, {"id": 2, "box": [0, 2, 1, 1]}],'
        ' "relations": [{"labels": [true], "values": [2]}]}',
    "float id in a relation":
        '{"blocks": ' + BLOCKS + ', "relations": [{"labels": [1.0], "values": [2]}]}',
    "list id in a relation":
        '{"blocks": ' + BLOCKS + ', "relations": [{"labels": [[1]], "values": [2]}]}',
    "null relations": '{"blocks": [], "relations": null}',
    "relation with a missing side": '{"blocks": ' + BLOCKS + ', "relations": [{"labels": [1]}]}',
    "relation with a 'captions' key":
        '{"blocks": ' + BLOCKS + ', "relations": [{"captions": [1], "values": [2]}]}',
    "text that is not a string": '{"blocks": [{"id": 1, "box": [0, 0, 1, 1], "text": 5}]}',
    "top level a list": "[]",
    "empty file": "",
    "not UTF-8": b'{"blocks": [], "x": "\xff"}',
}


@pytest.mark.parametrize("content", HOSTILE.values(), ids=HOSTILE.keys())
def test_hostile_answers_are_format_errors(tmp_path, content):
    path = tmp_path / "doc.json"
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(FormatError):
        load_document(path)


GT = {"template": "A",
      "blocks": [{"id": "k", "box": [0, 0, 80, 20], "text": "Surname"},
                 {"id": "v", "box": [0, 30, 80, 20], "text": "SALA"}],
      "relations": [{"labels": ["k"], "values": ["v"]}]}


def test_a_hostile_answer_does_not_stop_the_scoring(tmp_path, capsys):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir(), pred_dir.mkdir()
    names = ["good"] + [f"bad{i}" for i in range(len(HOSTILE))]
    for name in names:
        (gt_dir / f"{name}.json").write_text(json.dumps(GT), encoding="utf-8")
    (pred_dir / "good.json").write_text(json.dumps(GT), encoding="utf-8")
    for i, content in enumerate(HOSTILE.values()):
        path = pred_dir / f"bad{i}.json"
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    rep = score_directories(gt_dir, pred_dir)
    assert rep["counts"]["invalid"] == len(HOSTILE)
    assert rep["overall"]["R"] == pytest.approx(1 / len(names))
    # the format check survives them too
    assert main(["validate", "--pred", str(pred_dir)]) == 1
    assert f"invalid: {len(HOSTILE)}" in capsys.readouterr().out


def test_wrong_folders_are_errors_not_zero_scores(tmp_path):
    (tmp_path / "gt").mkdir()
    (tmp_path / "pred").mkdir()
    with pytest.raises(FormatError, match="no ground-truth"):
        score_directories(tmp_path / "gt", tmp_path / "pred")
    (tmp_path / "gt" / "d.json").write_text(json.dumps(GT), encoding="utf-8")
    with pytest.raises(FormatError, match="does not exist"):
        score_directories(tmp_path / "gt", tmp_path / "typo")
    # an empty prediction folder is a submission that answered nothing: scores 0
    assert score_directories(tmp_path / "gt", tmp_path / "pred")["overall"]["R"] == 0.0


# --------------------------------------------------------------------------- #
# degenerate documents
# --------------------------------------------------------------------------- #
def _doc(blocks, relations=()):
    return Document("d", list(blocks), list(relations), template="t")


def _rel(labels, values):
    return Relation(frozenset(labels), frozenset(values))


def test_ground_truth_without_blocks():
    s = score_document(_doc([]), _doc([Block("p", (0, 0, 10, 10), "x")]))
    # every predicted block overlaps nothing, so it is ignored
    assert s == {m: 1.0 for m in METRICS}


def test_zero_area_boxes_do_not_crash_or_match():
    gt = _doc([Block("k", (0, 0, 0, 0), "A"), Block("v", (5, 5, 0, 10), "B")],
              [_rel(["k"], ["v"])])
    s = score_document(gt, gt)
    assert s["detection"] == 0.0 and s["R"] == 0.0     # nothing has area to overlap


def test_one_box_over_the_whole_page_matches_nothing():
    gt = _doc([Block(str(i), (i * 100.0, 0, 80, 20), "x") for i in range(10)],
              [_rel(["0"], ["1"])])
    page = _doc([Block("page", (0, 0, 2000, 2000), "x"), Block("p2", (0, 0, 2000, 2000))],
                [_rel(["page"], ["p2"])])
    s = score_document(gt, page)
    assert s["R"] == 0.0 and s["exact_f1"] == 0.0 and s["reading"] == 0.0


def test_every_possible_relation_is_penalized():
    blocks = [Block(str(i), (i * 100.0, 0, 80, 20), "x") for i in range(8)]
    gt = _doc(blocks, [_rel([str(2 * i)], [str(2 * i + 1)]) for i in range(4)])
    spam = [_rel([str(a)], [str(b)]) for a in range(8) for b in range(8) if a != b]
    s = score_document(gt, _doc(blocks, spam))
    assert s["R"] == pytest.approx(2 * 4 / (4 + len(spam)))     # 4 hits among 56


def test_repeated_relations_count_once():
    blocks = [Block("k", (0, 0, 80, 20)), Block("v", (100, 0, 80, 20))]
    gt = _doc(blocks, [_rel(["k"], ["v"])])
    s = score_document(gt, _doc(blocks, [_rel(["k"], ["v"])] * 3))
    assert s["R"] == pytest.approx(2 / 4) and s["exact_f1"] == pytest.approx(2 / 4)


def test_unicode_text():
    gt = _doc([Block("a", (0, 0, 80, 20), "ŞAHİN Ελένη 李"), Block("b", (100, 0, 80, 20), "")])
    pred = _doc([Block("a", (0, 0, 80, 20), "SAHIN Ελένη 李"), Block("b", (100, 0, 80, 20), "")])
    assert score_document(gt, pred)["reading"] == pytest.approx(1 - (2 / 13) / 2)   # 13 characters, 2 differ


# --------------------------------------------------------------------------- #
# properties on random documents
# --------------------------------------------------------------------------- #
def _random_doc(rng: random.Random, n_blocks: int, n_rels: int, jitter: float = 0.0):
    blocks = []
    for i in range(n_blocks):
        x, y = (i % 6) * 100.0, (i // 6) * 30.0
        blocks.append(Block(f"b{i}", (x + rng.uniform(-jitter, jitter), y, 80.0, 20.0),
                            rng.choice(["", "A", "DOE", "1990-01-02", "ŞAHİN"])))
    ids = [b.id for b in blocks]
    rels = []
    for _ in range(n_rels):
        if len(ids) < 2:
            break
        k = rng.randint(2, min(4, len(ids)))
        picked = rng.sample(ids, k)
        cut = rng.randint(1, k - 1)
        rels.append(_rel(picked[:cut], picked[cut:]))
    return _doc(blocks, rels)


SEEDS = range(200)


@pytest.mark.parametrize("seed", SEEDS)
def test_metrics_stay_in_0_1_and_perfect_is_1(seed):
    rng = random.Random(seed)
    gt = _random_doc(rng, rng.randint(0, 25), rng.randint(0, 10))
    pred = _random_doc(rng, rng.randint(0, 30), rng.randint(0, 15), jitter=60.0)
    for m, v in score_document(gt, pred).items():
        assert 0.0 <= v <= 1.0, (m, v)
    assert score_document(gt, gt) == {m: 1.0 for m in METRICS}


@pytest.mark.parametrize("seed", SEEDS[:50])
def test_ids_and_order_do_not_matter(seed):
    rng = random.Random(seed)
    gt = _random_doc(rng, 20, 8)
    pred = _random_doc(rng, 22, 9, jitter=40.0)
    base = score_document(gt, pred)
    # rename the predicted ids (to ground-truth-like ones too) and shuffle everything
    names = [str(i) for i in range(len(pred.blocks))]
    rng.shuffle(names)
    new = dict(zip((b.id for b in pred.blocks), names))
    blocks = [Block(new[b.id], b.bbox, b.text) for b in pred.blocks]
    rels = [_rel([new[x] for x in r.labels], [new[x] for x in r.values]) for r in pred.relations]
    rng.shuffle(blocks), rng.shuffle(rels)
    assert score_document(gt, _doc(blocks, rels)) == pytest.approx(base)


def test_large_answers_score_quickly():
    rng = random.Random(0)
    gt = _random_doc(rng, 60, 30)
    blocks = [Block(f"p{i}", (rng.uniform(0, 600), rng.uniform(0, 300), 80.0, 20.0), "x" * 30)
              for i in range(5000)]
    ids = [b.id for b in blocks]
    rels = []
    for _ in range(5000):
        k = rng.sample(ids, 4)
        rels.append(_rel(k[:2], k[2:]))
    t0 = time.perf_counter()
    s = score_document(gt, _doc(blocks, rels))
    assert time.perf_counter() - t0 < 30
    assert all(0.0 <= v <= 1.0 for v in s.values())
