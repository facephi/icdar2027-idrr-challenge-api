"""Block builder on synthetic images: every word is a solid ink rectangle."""
import numpy as np
import pytest

from kvrel.blocks import build_blocks, split_phrases
from kvrel.schema import OcrBox

H = 16  # text height in pixels


def page(words, size=(200, 600)):
    """White page with black words; words = [(x, y, width), ...] of height H."""
    g = np.full(size, 235, dtype=np.uint8)
    for x, y, w in words:
        g[y:y + H, x:x + w] = 20
    return g


def blocks_of(text, box, words):
    return [(b.text, b.bbox) for b in build_blocks([OcrBox(text, box)], page(words))]


@pytest.mark.parametrize("text,phrases", [
    ("3. Nationality: HELLENIC", [["3. Nationality:", "HELLENIC"]]),
    ("9. Iss. office: A.E.A. 10. Height: 1,99", [["9. Iss. office:", "A.E.A.", "10. Height:", "1,99"]]),
    ("Surname\nGEORGIA", [["Surname"], ["GEORGIA"]]),
    ("Sex  F", [["Sex", "F"]]),
    ("16 Feb 96", [["16 Feb 96"]]),                 # numbers inside a value do not split
    ("Time 10:30", [["Time 10:30"]]),               # a colon without a space does not split
])
def test_split_phrases(text, phrases):
    assert split_phrases(text) == phrases


def test_label_and_value_on_one_line_split_at_the_right_gap():
    # "4. Sex:" then a narrow gap and "F"; the gap after "4." is as wide as the
    # one before "F", so only the text can tell which one is the boundary
    words = [(20, 50, 12), (39, 50, 30), (77, 50, 8)]
    out = blocks_of("4. Sex: F", (15, 45, 80, 26), words)
    assert out == [("4. Sex:", (20, 50, 49, H)), ("F", (77, 50, 8, H))]


def test_wide_gap_with_a_colon():
    words = [(20, 50, 120), (200, 50, 60)]
    out = blocks_of("Date of birth: 16 Feb 96", (15, 45, 250, 26), words)
    assert out == [("Date of birth:", (20, 50, 120, H)), ("16 Feb 96", (200, 50, 60, H))]


def test_box_wider_than_its_text_is_shrunk_to_the_ink():
    out = blocks_of("PD", (10, 45, 150, 26), [(60, 50, 30)])
    assert out == [("PD", (60, 50, 30, H))]


def test_stacked_lines_are_separate_blocks():
    words = [(20, 20, 140), (30, 46, 70), (30, 72, 80)]
    out = blocks_of("1. Surname\nGEORGIA\nGEORGIOU", (15, 15, 160, 80), words)
    assert [t for t, _ in out] == ["1. Surname", "GEORGIA", "GEORGIOU"]
    assert [bb[1] for _, bb in out] == [20, 46, 72]


def test_column_major_text_order_is_put_back_in_place():
    # image rows: "6. Place of birth:   VOLOS" / "Lieu de naissance:   VOLOS";
    # the OCR lists both labels first, then both values
    words = [(20, 20, 170), (260, 20, 50), (40, 46, 150), (260, 46, 50)]
    out = blocks_of("6. Place of birth:\nLieu de naissance:\nVOLOS\nVOLOS", (15, 15, 300, 55), words)
    by_text = {}
    for t, bb in out:
        by_text.setdefault(t, []).append(bb[0])
    assert by_text["6. Place of birth:"] == [20]
    assert by_text["Lieu de naissance:"] == [40]
    assert by_text["VOLOS"] == [260, 260]


def test_two_fields_on_one_line():
    words = [(10, 50, 140), (170, 50, 110), (330, 50, 90), (440, 50, 30)]
    out = blocks_of("9. Iss. office: A.E.A./N.P.C. 10. Height: 1,99", (5, 45, 480, 26), words)
    assert [t for t, _ in out] == ["9. Iss. office:", "A.E.A./N.P.C.", "10. Height:", "1,99"]
    assert [bb[0] for _, bb in out] == [10, 170, 330, 440]


def test_accents_join_their_row():
    g = page([(20, 50, 100)])
    g[45:47, 30:34] = 20                        # an accent 3 px above the letters
    out = build_blocks([OcrBox("Ύψος", (15, 40, 110, 30))], g)
    assert len(out) == 1 and out[0].bbox == (20, 45, 100, H + 5)


def test_blank_crop_falls_back_to_the_ocr_box():
    out = build_blocks([OcrBox("A\nB", (10, 10, 100, 40))], np.full((100, 200), 235, np.uint8))
    assert [(b.text, b.bbox) for b in out] == [("A", (10, 10, 100, 20)), ("B", (10, 30, 100, 20))]


def test_big_boxes_stay_fast():
    # a table-like box: 150 cells on one row, every gap a "weak" one; the full
    # search would take tens of seconds here (cubic in the phrase count)
    import time

    words = [(10 + k * 30, 50, 22) for k in range(150)]
    text = "  ".join(f"c{k:02d}" for k in range(150))
    t0 = time.perf_counter()
    out = build_blocks([OcrBox(text, (5, 45, 4520, 26))], page(words, size=(200, 4600)))
    assert time.perf_counter() - t0 < 2.0
    assert len(out) == 150
