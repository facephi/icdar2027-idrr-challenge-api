"""Scorer tests. The parametrized cases are the worked examples of the competition description."""
import json

import pytest

from kvrel.cli import main
from kvrel.io import FormatError, document_to_json, parse_document
from kvrel.schema import Block, Document, Relation
from kvrel.scoring import METRICS, DocResult, aggregate, iou, match_blocks, score_directories, score_document


def blk(bid: str, slot: int, text: str | None = None) -> Block:
    """A block in its own slot on a grid, so slots never overlap each other."""
    return Block(bid, (slot * 100.0, 0.0, 80.0, 20.0), text)


def rel(labels, values) -> Relation:
    return Relation(frozenset(labels), frozenset(values))


def doc(blocks, relations, template="t") -> Document:
    return Document("d", list(blocks), list(relations), template=template)


def R(gt: Document, pred: Document) -> float:
    return score_document(gt, pred)["R"]


# --------------------------------------------------------------------------- #
# worked examples (competition description)
# --------------------------------------------------------------------------- #
ADDR = [blk("addr", 0), blk("L1", 1), blk("L2", 2), blk("L3", 3)]
SURN = [blk(f"l{i}", i) for i in range(3)] + [blk(f"v{i}", 3 + i) for i in range(3)]
DOB = [blk("dob", 0), blk("date", 1)]

WORKED = [
    ("1:1 perfect",
     doc(DOB, [rel(["dob"], ["date"])]),
     doc(DOB, [rel(["dob"], ["date"])]), 1.0),
    ("address, one value line missing",
     doc(ADDR, [rel(["addr"], ["L1", "L2", "L3"])]),
     doc(ADDR, [rel(["addr"], ["L1", "L2"])]), 2 / 3),
    ("address, one extra value line",
     doc(ADDR, [rel(["addr"], ["L1", "L2", "L3"])]),
     doc(ADDR + [blk("L4", 4)], [rel(["addr"], ["L1", "L2", "L3", "L4"])]), 3 / 4),
    ("surname n:m, 2 of 3 label lines",
     doc(SURN, [rel(["l0", "l1", "l2"], ["v0", "v1", "v2"])]),
     doc(SURN, [rel(["l0", "l1"], ["v0", "v1", "v2"])]), 2 / 3),
    ("surname n:m, 2 of 3 on both sides",
     doc(SURN, [rel(["l0", "l1", "l2"], ["v0", "v1", "v2"])]),
     doc(SURN, [rel(["l0", "l1"], ["v0", "v1"])]), 4 / 9),
    ("address split into two relations",
     doc(ADDR, [rel(["addr"], ["L1", "L2", "L3"])]),
     doc(ADDR, [rel(["addr"], ["L1", "L2"]), rel(["addr"], ["L3"])]), 4 / 9),
    ("value linked to the wrong label",
     doc(DOB, [rel(["dob"], ["date"])]),
     doc([blk("doi", 5), blk("date", 1)], [rel(["doi"], ["date"])]), 0.0),
]


@pytest.mark.parametrize("name,gt,pred,expected", WORKED, ids=[w[0] for w in WORKED])
def test_worked_examples(name, gt, pred, expected):
    assert R(gt, pred) == pytest.approx(expected)


def test_worked_examples_round_like_the_description():
    published = [1.00, 0.67, 0.75, 0.67, 0.44, 0.44, 0.00]
    assert [round(R(gt, p), 2) for _, gt, p, _ in WORKED] == published


# --------------------------------------------------------------------------- #
# step 1 -- block matching
# --------------------------------------------------------------------------- #
def test_iou():
    a = (0.0, 0.0, 100.0, 20.0)
    assert iou(a, a) == 1.0
    assert iou(a, (200.0, 0.0, 100.0, 20.0)) == 0.0
    assert iou(a, (50.0, 0.0, 100.0, 20.0)) == pytest.approx(1 / 3)


@pytest.mark.parametrize("shift,matched", [(33.0, True), (34.0, False)])
def test_iou_threshold_is_050(shift, matched):
    # same-size boxes shifted by s: IoU = (100 - s) / (100 + s); 0.50 at s = 33.3
    gt = doc([Block("k", (0, 0, 100, 20)), Block("v", (0, 100, 100, 20))], [rel(["k"], ["v"])])
    pred = doc([Block("k", (shift, 0, 100, 20)), Block("v", (0, 100, 100, 20))], [rel(["k"], ["v"])])
    assert R(gt, pred) == (1.0 if matched else 0.0)


def test_matching_is_one_to_one():
    gt = [Block("g", (0, 0, 100, 20))]
    pred = [Block("p1", (5, 0, 100, 20)), Block("p2", (0, 0, 100, 20))]
    assert match_blocks(gt, pred) == {"p2": "g"}       # the better overlap wins


def test_duplicate_predicted_block_counts_as_extra():
    gt = doc([blk("k", 0), blk("v", 1)], [rel(["k"], ["v"])])
    pred = doc([blk("k", 0), blk("v", 1), Block("v_dup", (102.0, 0.0, 80.0, 20.0))],
               [rel(["k"], ["v", "v_dup"])])
    assert R(gt, pred) == pytest.approx(0.5)            # J(V) = 1/2


def test_unmatched_block_cannot_borrow_a_ground_truth_id():
    gt = doc([blk("1", 0), blk("2", 1)], [rel(["1"], ["2"])])
    # predicted block "2" sits somewhere else: same id, but it matches nothing
    pred = doc([blk("1", 0), blk("2", 7)], [rel(["1"], ["2"])])
    assert R(gt, pred) == 0.0


# --------------------------------------------------------------------------- #
# steps 2-3 -- relations
# --------------------------------------------------------------------------- #
def test_shared_value_two_relations():
    blocks = [blk("a", 0), blk("b", 1), blk("v", 2)]
    gt = doc(blocks, [rel(["a"], ["v"]), rel(["b"], ["v"])])
    assert R(gt, doc(blocks, [rel(["a"], ["v"]), rel(["b"], ["v"])])) == 1.0
    # merging the two fields into one relation: one pair at 1/2, G=2, P=1
    assert R(gt, doc(blocks, [rel(["a", "b"], ["v"])])) == pytest.approx(1 / 3)


def test_swapped_roles_score_zero():
    gt = doc(DOB, [rel(["dob"], ["date"])])
    assert R(gt, doc(DOB, [rel(["date"], ["dob"])])) == 0.0


def test_empty_prediction_scores_zero():
    gt = doc(DOB, [rel(["dob"], ["date"])])
    assert R(gt, Document.empty("d")) == 0.0


def test_no_relations_anywhere_scores_one():
    assert R(doc(DOB, []), doc(DOB, [])) == 1.0


def test_exact_f1():
    gt = doc(ADDR, [rel(["addr"], ["L1", "L2", "L3"])])
    s = score_document(gt, doc(ADDR, [rel(["addr"], ["L1", "L2"])]))
    assert s["exact_f1"] == 0.0 and s["R"] == pytest.approx(2 / 3)
    assert score_document(gt, gt)["exact_f1"] == 1.0


# --------------------------------------------------------------------------- #
# reported metrics
# --------------------------------------------------------------------------- #
def test_detection_hmean():
    gt = doc([blk("a", 0), blk("b", 1)], [])
    # "c" overlaps "b" below the IoU threshold: a wrong block, it counts
    pred = doc([blk("a", 0), blk("b", 1), Block("c", (150.0, 0.0, 80.0, 20.0))], [])
    assert score_document(gt, pred)["detection"] == pytest.approx(0.8)   # 2*2/(2+3)


def test_unannotated_blocks_are_ignored_for_detection():
    gt = doc([blk("a", 0), blk("b", 1)], [])
    pred = doc([blk("a", 0), blk("b", 1), blk("furniture", 5)], [])
    assert score_document(gt, pred)["detection"] == 1.0


def test_furniture_only_relation_is_ignored():
    gt = doc([blk("l", 0), blk("v", 1)], [rel(["l"], ["v"])])
    pred = doc([blk("l", 0), blk("v", 1), blk("title", 5), blk("issuer", 6)],
               [rel(["l"], ["v"]), rel(["title"], ["issuer"])])
    assert R(gt, pred) == 1.0
    assert score_document(gt, pred)["exact_f1"] == 1.0


def test_unannotated_block_inside_a_real_relation_still_costs():
    gt = doc([blk("l", 0), blk("v", 1)], [rel(["l"], ["v"])])
    pred = doc([blk("l", 0), blk("v", 1), blk("title", 5)], [rel(["l"], ["v", "title"])])
    assert R(gt, pred) == pytest.approx(0.5)                 # J(values) = 1/2


def test_reading():
    gt = doc([blk("a", 0, "SURNAME"), blk("b", 1, "PONS"), blk("c", 2, "SALA")], [])
    pred = doc([blk("a", 0, "SURNAME"), blk("b", 1, "P0NS"), blk("c", 2)], [])
    # NED: 0 (exact), 1/4 (one substitution), 1 (no predicted text)
    assert score_document(gt, pred)["reading"] == pytest.approx(1 - (0 + 0.25 + 1) / 3)


def test_reading_raw_and_nfc():
    # "PEÑA" with Ñ as one code point (NFC) and as N + combining tilde (NFD)
    gt = doc([blk("a", 0, "PE\u00d1A")], [])
    pred = doc([blk("a", 0, "PEN\u0303A")], [])
    s = score_document(gt, pred)
    assert s["reading"] == pytest.approx(1 - 2 / 5)      # substitution + insertion
    assert s["reading_nfc"] == 1.0
    assert s["reading_nfc_nodiac"] == 1.0


@pytest.mark.parametrize("gt_text,pred_text,raw,nfc,nodiac", [
    ("PE\u00d1A", "PENA", 0.75, 0.75, 1.0),                      # accent missed
    ("\u015eAH\u0130N", "SAHIN", 0.6, 0.6, 1.0),                  # Turkish S-cedilla, dotted I
    ("\u0419\u0410", "\u0418\u0410", 0.5, 0.5, 1.0),            # Russian short i vs i
    ("\u00d8STER", "OSTER", 0.8, 0.8, 1.0),                        # O with a stroke
    ("\u0141\u00d3D\u0179", "LODZ", 0.25, 0.25, 1.0),              # Polish L with a stroke
    ("\u0110OR\u0110E", "DORDE", 0.6, 0.6, 1.0),                    # Serbian D with a bar
    ("STRA\u00dfE", "STRASE", 5 / 6, 5 / 6, 5 / 6),                # sharp s is a letter: stays
    ("I\u015eIK", "ISIK", 0.75, 0.75, 1.0),                        # S-cedilla
    ("\u0131\u015f\u0131k", "isik", 0.25, 0.25, 1.0),              # dotless i folds to i
    ("PENA", "PE\u00d1A", 0.75, 0.75, 1.0),                      # accent invented
    ("PENA", "pena", 0.0, 0.0, 0.0),                              # case still counts
])
def test_reading_variants(gt_text, pred_text, raw, nfc, nodiac):
    s = score_document(doc([blk("a", 0, gt_text)], []), doc([blk("a", 0, pred_text)], []))
    assert (s["reading"], s["reading_nfc"], s["reading_nfc_nodiac"]) == \
        pytest.approx((raw, nfc, nodiac))


def test_ranking_is_unrounded_and_printed_with_four_decimals(tmp_path, capsys):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir(), pred_dir.mkdir()
    for i in range(3):
        _write(gt_dir / f"d{i}.json", GT_JSON)
    _write(pred_dir / "d0.json", GT_JSON)                 # 1 of 3 documents right
    out = tmp_path / "report.json"
    assert main(["score", "--gt", str(gt_dir), "--pred", str(pred_dir), "--out", str(out)]) == 0
    assert "R (ranking) = 0.3333" in capsys.readouterr().out
    assert json.loads(out.read_text())["overall"]["R"] == 1 / 3


# --------------------------------------------------------------------------- #
# step 4 -- averaging, files, CLI
# --------------------------------------------------------------------------- #
def _res(template, r):
    return DocResult("d", template, "ok", {m: r for m in METRICS})


def test_templates_weigh_the_same():
    rep = aggregate([_res("A", 1.0), _res("A", 1.0), _res("A", 1.0), _res("B", 0.0)])
    assert rep["overall"]["R"] == pytest.approx(0.5)        # not 0.75


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


GT_JSON = {
    "template": "A",
    "image": {"width": 1000, "height": 600},
    "blocks": [{"id": "k", "box": [0, 0, 80, 20], "text": "Surname"},
               {"id": "v", "box": [0, 30, 80, 20], "text": "SALA"}],
    "relations": [{"labels": ["k"], "values": ["v"]}],
}


def test_score_directories_handles_missing_and_invalid(tmp_path):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir(), pred_dir.mkdir()
    for name in ("ok", "missing", "invalid"):
        _write(gt_dir / f"{name}.json", GT_JSON)
    _write(pred_dir / "ok.json", {k: v for k, v in GT_JSON.items() if k != "template"})
    (pred_dir / "invalid.json").write_text("{not json", encoding="utf-8")
    _write(pred_dir / "stray.json", GT_JSON)

    rep = score_directories(gt_dir, pred_dir)
    status = {d["doc_id"]: (d["status"], d["R"]) for d in rep["per_document"]}
    assert status == {"ok": ("ok", 1.0), "missing": ("missing", 0.0), "invalid": ("invalid", 0.0)}
    assert rep["counts"]["unmatched_prediction_files"] == 1
    assert rep["overall"]["R"] == pytest.approx(1 / 3)


def test_cli_score(tmp_path, capsys):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir(), pred_dir.mkdir()
    _write(gt_dir / "doc.json", GT_JSON)
    _write(pred_dir / "doc.json", GT_JSON)
    out = tmp_path / "report.json"
    assert main(["score", "--gt", str(gt_dir), "--pred", str(pred_dir), "--out", str(out)]) == 0
    assert "R (ranking) = 1.0000" in capsys.readouterr().out
    assert json.loads(out.read_text())["overall"]["R"] == 1.0


# --------------------------------------------------------------------------- #
# format validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [
    {"blocks": [{"id": "a", "box": [0, 0, 1, 1]}], "relations": [{"labels": ["a"], "values": ["zz"]}]},
    {"blocks": [{"id": "a", "box": [0, 0, 1, 1]}], "relations": [{"labels": [], "values": ["a"]}]},
    {"blocks": [{"id": "a", "box": [0, 0, 1, 1]}, {"id": "a", "box": [0, 0, 1, 1]}]},
    {"blocks": [{"id": "a", "box": [0, 0, 1]}]},
    {"blocks": [{"id": "a", "box": [0, 0, -1, 1]}]},
])
def test_invalid_files_are_rejected(bad):
    with pytest.raises(FormatError):
        parse_document(bad, "d")


# --------------------------------------------------------------------------- #
# competition output format (example from the competition description)
# --------------------------------------------------------------------------- #
OUTPUT_EXAMPLE = {
    "blocks": [
        {"id": 1, "box": [412, 188, 236, 24]},
        {"id": 2, "box": [418, 220, 160, 30]},
        {"id": 3, "box": [418, 256, 172, 30]},
    ],
    "relations": [{"labels": [1], "values": [2, 3]}],
}


def test_output_example_parses_and_scores_itself():
    pred = parse_document(OUTPUT_EXAMPLE, "d")
    gt = parse_document({**OUTPUT_EXAMPLE, "template": "t"}, "d", require_template=True)
    assert [b.id for b in pred.blocks] == ["1", "2", "3"]
    assert pred.relations == [rel(["1"], ["2", "3"])]
    assert score_document(gt, pred)["R"] == 1.0


def test_output_round_trips_exactly():
    out = document_to_json(parse_document(OUTPUT_EXAMPLE, "d"))
    assert json.dumps(out, sort_keys=True) == json.dumps(OUTPUT_EXAMPLE, sort_keys=True)


def test_old_bbox_key_is_rejected_with_a_clear_message():
    with pytest.raises(FormatError, match="'box'"):
        parse_document({"blocks": [{"id": 1, "bbox": [0, 0, 1, 1]}]}, "d")


def test_boolean_id_is_rejected():
    with pytest.raises(FormatError):
        parse_document({"blocks": [{"id": True, "box": [0, 0, 1, 1]}]}, "d")


def test_template_from_subfolder_with_flat_predictions(tmp_path):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    (gt_dir / "tplA").mkdir(parents=True)
    (gt_dir / "tplB").mkdir(parents=True)
    pred_dir.mkdir()
    _write(gt_dir / "tplA" / "a1.json", OUTPUT_EXAMPLE)     # no template key
    _write(gt_dir / "tplB" / "b1.json", OUTPUT_EXAMPLE)
    _write(pred_dir / "a1.json", OUTPUT_EXAMPLE)            # flat prediction folder
    rep = score_directories(gt_dir, pred_dir)
    assert rep["per_template"]["tplA"]["R"] == 1.0
    assert rep["per_template"]["tplB"]["R"] == 0.0          # b1 is missing
    assert rep["overall"]["R"] == pytest.approx(0.5)


def test_flat_ground_truth_without_template_is_an_error(tmp_path):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir(), pred_dir.mkdir()
    _write(gt_dir / "doc.json", OUTPUT_EXAMPLE)
    with pytest.raises(FormatError):
        score_directories(gt_dir, pred_dir)


# --------------------------------------------------------------------------- #
# submission rules, platform mode, format check
# --------------------------------------------------------------------------- #
def test_block_both_label_and_value_in_one_relation_is_invalid():
    bad = {"blocks": [{"id": 1, "box": [0, 0, 1, 1]}, {"id": 2, "box": [0, 2, 1, 1]}],
           "relations": [{"labels": [1], "values": [1, 2]}]}
    with pytest.raises(FormatError, match="both label and value"):
        parse_document(bad, "d")


def test_block_may_be_label_in_one_relation_and_value_in_another():
    ok = {"blocks": [{"id": i, "box": [0, 2 * i, 1, 1]} for i in (1, 2, 3)],
          "relations": [{"labels": [1], "values": [2]}, {"labels": [2], "values": [3]}]}
    assert len(parse_document(ok, "d").relations) == 2


def test_public_mode_returns_only_overall_rounded_metrics(tmp_path, capsys):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir(), pred_dir.mkdir()
    _write(gt_dir / "doc.json", GT_JSON)
    _write(pred_dir / "doc.json", {"blocks": GT_JSON["blocks"],
                                   "relations": [{"labels": ["k"], "values": ["v"]}]})
    out = tmp_path / "public.json"
    assert main(["score", "--gt", str(gt_dir), "--pred", str(pred_dir),
                 "--public", "--out", str(out)]) == 0
    summary = json.loads(out.read_text())
    assert summary == {"R": 1.0, "detection": 1.0, "reading": 1.0, "reading_nfc": 1.0,
                       "reading_nfc_nodiac": 1.0}
    assert "per_template" not in capsys.readouterr().out


def test_public_summary_has_two_decimals():
    from kvrel.scoring import public_summary

    report = {"overall": {"R": 1 / 3, "detection": 0.8766, "reading": 0.5,
                          "reading_nfc": 0.12345, "reading_nfc_nodiac": 0.999}}
    assert public_summary(report) == {"R": 0.33, "detection": 0.88, "reading": 0.5,
                                      "reading_nfc": 0.12, "reading_nfc_nodiac": 1.0}


def test_validate_against_input_images(tmp_path, capsys):
    inp, outp = tmp_path / "input", tmp_path / "output"
    inp.mkdir(), outp.mkdir()
    for doc_id in ("a", "b", "c"):
        (inp / f"{doc_id}.jpg").write_bytes(b"")
    _write(outp / "a.json", OUTPUT_EXAMPLE)
    (outp / "b.json").write_text('{"blocks": [{"id": 1, "bbox": [0, 0, 1, 1]}]}', encoding="utf-8")
    assert main(["validate", "--pred", str(outp), "--input", str(inp)]) == 1
    text = capsys.readouterr().out
    assert "valid: 1  missing: 1  invalid: 1" in text and "missing  c" in text

    _write(outp / "b.json", OUTPUT_EXAMPLE)
    _write(outp / "c.json", OUTPUT_EXAMPLE)
    assert main(["validate", "--pred", str(outp), "--input", str(inp)]) == 0
