"""kvrel split-gt: whole templates aside as a pseudo-test set."""
import json

import pytest

from kvrel.cli import main
from kvrel.io import FormatError

DOC = {"blocks": [{"id": 1, "box": [10, 10, 50, 12], "text": "Surname"},
                  {"id": 2, "box": [70, 10, 50, 12], "text": "DOE"}],
       "relations": [{"labels": [1], "values": [2]}]}


def test_split_sets_whole_templates_aside(tmp_path, capsys):
    for c in ("alb", "esp", "fin"):
        for n in ("same", "other"):
            f = tmp_path / "gt" / c / "positive" / f"{n}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({**DOC, "template": c}), encoding="utf-8")
    out = tmp_path / "split"
    assert main(["split-gt", "--gt", str(tmp_path / "gt"), "--test", "alb,fin", "--out", str(out)]) == 0
    rel = lambda side: sorted(p.relative_to(out / side).as_posix() for p in (out / side).rglob("*.json"))
    assert rel("train") == ["esp/positive/other.json", "esp/positive/same.json"]
    assert rel("pseudo_test") == ["alb/positive/other.json", "alb/positive/same.json",
                                  "fin/positive/other.json", "fin/positive/same.json"]
    assert "pseudo_test: 4 documents, 2 templates" in capsys.readouterr().out
    # never into a folder that already has files, and only templates that exist
    with pytest.raises(FormatError, match="empty folder"):
        main(["split-gt", "--gt", str(tmp_path / "gt"), "--test", "alb", "--out", str(out)])
    with pytest.raises(FormatError, match="xyz"):
        main(["split-gt", "--gt", str(tmp_path / "gt"), "--test", "alb,xyz", "--out", str(tmp_path / "s2")])
