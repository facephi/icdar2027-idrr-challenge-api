"""Relation model: lexicon, assembly, training on synthetic templates, save/load."""
import json
import random

import numpy as np
import pytest

from kvrel.io import save_document
from kvrel.relations import Lexicon, RelationModel, assemble, normalize_label
from kvrel.schema import Block, Document, Relation
from kvrel.scoring import score_document


def test_normalize_label():
    assert normalize_label("10. Ύψος/Height:") == "υψος/height"
    assert normalize_label("1) Surname") == "surname"


def test_lexicon_matches_halves_of_bilingual_labels():
    lex = Lexicon(["1. Επώνυμο/Surname", "Date of birth:"])
    assert lex.score("Surname") == 1.0
    assert lex.score("2. Apellido/Surname:") == 1.0
    assert lex.score("Date of brith") > 0.8
    assert lex.score("KARAGIANNIS") < 0.6
    assert Lexicon().score("Surname") == 0.0


def test_assemble_groups_and_links():
    # 0: label, 1+2: two value lines, 3: label, 4: value, 5: furniture
    pairs = [(0, 1), (0, 2), (1, 2), (2, 1), (3, 4), (0, 4), (5, 0), (4, 5)]
    p_link = np.array([0.9, 0.6, 0.0, 0.0, 0.8, 0.4, 0.1, 0.2])
    p_cont = np.array([0.0, 0.0, 0.9, 0.7, 0.0, 0.0, 0.0, 0.0])
    rels = assemble(6, pairs, p_link, p_cont, t_link=0.5, t_cont=0.5)
    assert sorted((sorted(L), sorted(V)) for L, V in rels) == [([0], [1, 2]), ([3], [4])]


def test_assemble_uses_each_group_once():
    pairs = [(0, 1), (0, 2)]
    rels = assemble(3, pairs, np.array([0.9, 0.8]), np.zeros(2), 0.5, 0.5)
    assert rels == [([0], [1])]


# --------------------------------------------------------------------------- #
# synthetic templates: labels with the value to the right or below
# --------------------------------------------------------------------------- #
FIELDS = ["Surname", "Given names", "Date of birth", "Nationality", "Sex", "Place of birth"]
VALUES = ["GARCIA", "ANA MARIA", "12 MAR 1990", "ESP", "F", "MADRID"]


def synthetic_doc(doc_id, template, layout, rng):
    blocks, rels, y = [], [], 60
    blocks.append(Block("t", (40, 10, 300, 30), "IDENTITY CARD"))       # furniture
    for k, (lab, val) in enumerate(zip(FIELDS, VALUES)):
        lx = 40 + rng.randint(-3, 3)
        lid, vid = f"l{k}", f"v{k}"
        if layout == "right":
            blocks += [Block(lid, (lx, y, 12 * len(lab) + 10, 18), lab + ":"),
                       Block(vid, (lx + 230, y, 14 * len(val), 18), val)]
            y += 34
        else:
            blocks += [Block(lid, (lx, y, 10 * len(lab), 14), lab),
                       Block(vid, (lx + 4, y + 20, 14 * len(val), 18), val)]
            y += 52
        rels.append(Relation(frozenset([lid]), frozenset([vid])))
    return Document(doc_id, blocks, rels, template=template)


@pytest.fixture
def synthetic_gt(tmp_path):
    rng = random.Random(0)
    root = tmp_path / "gt"
    for t, layout in [("A", "right"), ("B", "below"), ("C", "right"), ("D", "below")]:
        (root / t).mkdir(parents=True)
        for n in range(6):
            doc = synthetic_doc(f"{t}{n}", t, layout, rng)
            save_document(doc, root / t / f"{t}{n}.json")
    return root


def test_train_tune_save_load_predict(synthetic_gt, tmp_path):
    from kvrel.train import train

    report = train(synthetic_gt, tmp_path / "model", n_folds=4, quick=True)
    assert report["folds"].startswith("4 folds, templates held out")
    assert report["best"]["R"] > 0.9                  # held-out templates
    model = RelationModel.load(tmp_path / "model")
    meta = json.loads((tmp_path / "model" / "meta.json").read_text(encoding="utf-8"))
    assert meta["templates"] == 4 and meta["blocks"] == "gt"
    doc = synthetic_doc("x", "E", "right", random.Random(1))
    pred = Document("x", doc.blocks, model.predict(doc.blocks))
    assert score_document(doc, pred)["R"] == 1.0
    assert all("t" not in r.labels | r.values for r in pred.relations)   # furniture left alone


def test_lexicon_leaves_the_own_template_out(synthetic_gt):
    from kvrel.train import _lexicons, load_samples

    samples = load_samples(synthetic_gt)
    loto, full = _lexicons(samples)
    assert "surname" in full.entries
    assert set(loto) == {"A", "B", "C", "D"}
    # every template uses the same labels here, so the others still cover them
    assert "surname" in loto["A"].entries


def test_fold_count_and_single_document(synthetic_gt, tmp_path):
    from kvrel.train import folds_for, load_samples, train

    samples = load_samples(synthetic_gt)
    with pytest.raises(ValueError):
        folds_for(samples, 1)
    one = tmp_path / "one" / "A"
    one.mkdir(parents=True)
    (one / "A0.json").write_bytes((synthetic_gt / "A" / "A0.json").read_bytes())
    report = train(tmp_path / "one", tmp_path / "model", quick=True)
    assert report["folds"].startswith("none")
    assert RelationModel.load(tmp_path / "model").t_link == 0.5


def test_file_names_may_repeat_across_templates(synthetic_gt):
    from kvrel.train import load_samples

    (synthetic_gt / "B" / "A0.json").write_bytes((synthetic_gt / "B" / "B0.json").read_bytes())
    keys = [s.doc_id for s in load_samples(synthetic_gt)]
    assert "A/A0" in keys and "B/A0" in keys and len(keys) == len(set(keys)) == 25


def test_ocr_training_pairs_documents_by_path(tmp_path):
    """IDNet layout: <country>/positive/<name>; the same names in every country,
    each document with its own layout, so a wrong pairing loses relations."""
    import json

    from PIL import Image, ImageDraw

    from kvrel.io import FormatError
    from kvrel.train import load_samples

    rng = random.Random(1)
    gt_root, ocr_root, img_root = tmp_path / "gt", tmp_path / "ocr", tmp_path / "images"
    expected = {}
    for country, layout in (("alb", "right"), ("esp", "below")):
        for name in ("x", "y"):
            doc = synthetic_doc(name, country, layout, rng)
            key = f"{country}/positive/{name}"
            for root in (gt_root, ocr_root, img_root):
                (root / country / "positive").mkdir(parents=True, exist_ok=True)
            save_document(doc, gt_root / f"{key}.json")
            im = Image.new("RGB", (900, 700), "white")
            draw = ImageDraw.Draw(im)
            for b in doc.blocks:
                x, y, w, h = b.bbox
                draw.rectangle([x, y + 2, x + w - 1, y + h - 3], fill="black")
            im.save(img_root / f"{key}.png")
            (ocr_root / f"{key}.json").write_text(json.dumps({
                "image": {"width": 900, "height": 700},
                "ocr": [{"text": b.text, "box": list(b.bbox), "category": "Text"}
                        for b in doc.blocks]}), encoding="utf-8")
            expected[key] = len(doc.relations)
    samples = load_samples(gt_root, ocr_root, img_root)
    assert {s.doc_id: int(sum(s.y_link)) for s in samples} == expected

    # OCR files in another layout: paired by file name, which repeats here
    flat = tmp_path / "ocr_by_country"
    for key in expected:
        c, _, n = key.split("/")
        (flat / c).mkdir(parents=True, exist_ok=True)
        (flat / c / f"{n}.json").write_bytes((ocr_root / f"{key}.json").read_bytes())
    with pytest.raises(FormatError, match="two OCR files named 'x'.*same folders"):
        load_samples(gt_root, flat, img_root)
    # one country's OCR alone (run on images/alb): never paired with the other country
    with pytest.raises(FormatError, match="same folders"):
        load_samples(gt_root, ocr_root / "alb", img_root)
    # unique names: a flat folder still pairs by file name
    only_alb = tmp_path / "gt_alb"
    (only_alb / "alb").mkdir(parents=True)
    for n in ("x", "y"):
        (only_alb / "alb" / f"{n}.json").write_bytes((gt_root / f"alb/positive/{n}.json").read_bytes())
    samples = load_samples(only_alb, flat / "alb", img_root / "alb" / "positive")
    assert {s.doc_id: int(sum(s.y_link)) for s in samples} == \
        {"alb/x": expected["alb/positive/x"], "alb/y": expected["alb/positive/y"]}
