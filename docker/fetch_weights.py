"""Download the dots.ocr weights at image build time (the only step with network).

Usage: python fetch_weights.py <revision> <target_dir>

Writes the resolved commit sha to <target_dir>/REVISION so every image records
exactly which weights it carries.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "rednote-hilab/dots.ocr"


def main() -> None:
    revision, target = sys.argv[1], Path(sys.argv[2])
    sha = HfApi().model_info(REPO, revision=revision).sha
    snapshot_download(REPO, revision=sha, local_dir=str(target))
    (target / "REVISION").write_text(f"{REPO}@{sha}\n", encoding="utf-8")
    print(f"dots.ocr weights: {REPO}@{sha} -> {target}")


if __name__ == "__main__":
    main()
