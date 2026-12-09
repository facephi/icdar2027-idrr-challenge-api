"""Set whole templates of a ground-truth set aside as a pseudo-test set."""
from __future__ import annotations

import shutil
from pathlib import Path

from kvrel.io import FormatError, load_document


def split_ground_truth(gt_dir: str | Path, out_dir: str | Path,
                       test_templates) -> dict[str, dict[str, int]]:
    """Copy a ground-truth set into ``out/train`` and ``out/pseudo_test``.

    Whole templates go to the pseudo-test side, as in the competition, whose test
    templates are never seen in training. Files keep their path below ``gt_dir``,
    so both halves pair with the same image folder. Returns the documents per
    template on each side.
    """
    gt_dir, out_dir = Path(gt_dir), Path(out_dir)
    test = set(test_templates)
    sides = {"train": out_dir / "train", "pseudo_test": out_dir / "pseudo_test"}
    for side in sides.values():
        if side.exists() and any(side.rglob("*.json")):
            raise FormatError(f"{side} already has ground-truth files: split into an empty folder")
    counts: dict[str, dict[str, int]] = {"train": {}, "pseudo_test": {}}
    files = []
    for path in sorted(gt_dir.rglob("*.json")):
        rel = path.relative_to(gt_dir)
        folder = rel.parts[0] if len(rel.parts) > 1 else None
        doc = load_document(path, require_template=True, default_template=folder)
        files.append((path, rel, doc.template))
    unknown = test - {t for _, _, t in files}
    if unknown:
        raise FormatError(f"no ground truth for the test templates {sorted(unknown)}")
    for path, rel, template in files:
        side = "pseudo_test" if template in test else "train"
        target = sides[side] / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        counts[side][template] = counts[side].get(template, 0) + 1
    return counts
