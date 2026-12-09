"""idnet_gt/fetch_images.py: manifest from a local IDNet copy, fetch by byte ranges."""
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "fetch_images", Path(__file__).resolve().parents[1] / "idnet_gt" / "fetch_images.py")
fi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fi)


class LocalRanges:
    """A zip on disk standing in for a Zenodo URL; counts the requests."""
    files: dict = {}
    requests = 0

    def __init__(self, url):
        self.path = self.files[url]
        self.size = self.path.stat().st_size

    def read(self, start, end):
        LocalRanges.requests += 1
        with open(self.path, "rb") as f:
            f.seek(start)
            return f.read(end - start)


def _png(seed: int, n: int = 3000) -> bytes:
    return b"\x89PNG" + hashlib.sha256(str(seed).encode()).digest() * (n // 32)


@pytest.fixture
def idnet(tmp_path, monkeypatch):
    """Two templates; fin is in both archive versions but only the new one matches."""
    images = tmp_path / "IDNet"
    gt = tmp_path / "idnet_gt"
    content = {"fin": {f"generated.photos_v3_{i:07d}.png": _png(i) for i in range(4)} | {"f1.png": _png(4)},
               "alb": {f"same.png": _png(100), "a1.png": _png(101)}}
    for tmpl, files in content.items():
        split = "pseudo_test" if tmpl == "alb" else "train"
        for name, data in files.items():
            p = images / tmpl / "positive" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            g = gt / split / tmpl / "positive" / (name[:-4] + ".json")
            g.parent.mkdir(parents=True, exist_ok=True)
            g.write_text("{}")
    content["fin"]["not_annotated.png"] = _png(7)          # drawn, not annotated (yet)
    (images / "fin" / "positive" / "not_annotated.png").write_bytes(_png(7))

    def make_zip(name, folder, files, method=zipfile.ZIP_DEFLATED, extra=()):
        z = tmp_path / "zenodo" / name
        z.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(z, "w", method) as zf:
            for fname, data in list(files.items()) + list(extra):
                zf.writestr(f"{folder}/positive/{fname}", data)
                zf.writestr(f"{folder}/fraud1_copy_and_move/{fname}", data[::-1])
        return z

    old_fin = {k: v + b"old" for k, v in content["fin"].items()}          # different bytes
    zips = {
        ("10602369", "fin.zip"): make_zip("fin_old.zip", "fin", old_fin),
        ("13852734", "FIN.zip"): make_zip("FIN.zip", "FIN", content["fin"], zipfile.ZIP_STORED,
                                          extra=[("other.png", _png(9))]),
        ("10611634", "alb.zip"): make_zip("alb.zip", "albania_dl", content["alb"]),  # cf. "arizona_dl"
    }
    LocalRanges.files = {fi.ZENODO.format(record=r, key=k): p for (r, k), p in zips.items()}
    for tmpl, versions in fi.ARCHIVES.items():   # versions we did not build: an empty zip
        for r, k in versions:
            url = fi.ZENODO.format(record=r, key=k)
            if url not in LocalRanges.files:
                LocalRanges.files[url] = make_zip(f"{r}_{k}", tmpl, {})
    LocalRanges.requests = 0
    return tmp_path, images, gt, content


def test_manifest_lists_every_image_and_picks_the_matching_archive(idnet):
    tmp, images, gt, content = idnet
    res = fi.make_manifest(images, gt, folder=gt, open_source=LocalRanges)
    assert res == {"images": 8, "templates": 2}
    assert b"\r" not in (gt / "images.sha256").read_bytes()
    lines = (gt / "images.sha256").read_text().splitlines()
    assert lines[0].split() == [hashlib.sha256(content["alb"]["a1.png"]).hexdigest(), "alb/positive/a1.png"]
    assert any(line.endswith("  fin/positive/not_annotated.png") for line in lines)
    sources = json.loads((gt / "sources.json").read_text())
    assert sources["fin"]["file"] == "FIN.zip" and sources["fin"]["folder"] == "FIN"
    assert sources["alb"]["file"] == "alb.zip" and sources["alb"]["folder"] == "albania_dl"


def test_fetch_downloads_only_the_listed_images_and_checks_them(idnet):
    tmp, images, gt, content = idnet
    fi.make_manifest(images, gt, folder=gt, open_source=LocalRanges)
    LocalRanges.requests = 0
    out = tmp / "out"
    res = fi.fetch(out, folder=gt, open_source=LocalRanges)
    assert res == {"downloaded": 8, "already there": 0}
    for tmpl, files in content.items():
        for name, data in files.items():
            assert (out / tmpl / "positive" / name).read_bytes() == data
    assert not (out / "fin" / "positive" / "other.png").exists()
    assert not list(out.rglob("*.part"))
    assert LocalRanges.requests < 20               # table of contents + grouped ranges

    # a second run finds everything in place; a damaged file is fetched again
    (out / "fin" / "positive" / "f1.png").write_bytes(b"broken")
    res = fi.fetch(out, folder=gt, open_source=LocalRanges)
    assert res == {"downloaded": 1, "already there": 7}
    assert (out / "fin" / "positive" / "f1.png").read_bytes() == content["fin"]["f1.png"]


def test_fetch_one_template_and_refuse_wrong_bytes(idnet):
    tmp, images, gt, content = idnet
    fi.make_manifest(images, gt, folder=gt, open_source=LocalRanges)
    res = fi.fetch(tmp / "out", folder=gt, templates=["alb"], open_source=LocalRanges)
    assert res["downloaded"] == 2 and not (tmp / "out" / "fin").exists()
    with pytest.raises(fi.FetchError, match="no images listed"):
        fi.fetch(tmp / "out", folder=gt, templates=["xyz"], open_source=LocalRanges)

    manifest = gt / "images.sha256"
    manifest.write_text(manifest.read_text().replace(
        hashlib.sha256(content["fin"]["generated.photos_v3_0000000.png"]).hexdigest(), "0" * 64))
    with pytest.raises(fi.FetchError, match="SHA-256 differs"):
        fi.fetch(tmp / "out2", folder=gt, templates=["fin"], open_source=LocalRanges)


def test_manifest_fails_when_no_archive_matches(idnet):
    tmp, images, gt, content = idnet
    (images / "alb" / "positive" / "a1.png").write_bytes(b"edited by hand")
    with pytest.raises(fi.FetchError, match="alb: no Zenodo archive holds these images"):
        fi.make_manifest(images, gt, folder=gt, open_source=LocalRanges)


def test_fetch_without_manifest_says_what_to_do(tmp_path):
    with pytest.raises(fi.FetchError, match="run the 'manifest' command first"):
        fi.fetch(tmp_path / "out", folder=tmp_path, open_source=LocalRanges)


def test_manifest_without_gt_and_rerun_next_to_its_own_files(idnet):
    tmp, images, gt, content = idnet
    assert fi.make_manifest(images, folder=gt, open_source=LocalRanges)["images"] == 8
    # the manifest files sit in the ground-truth folder; a second run must not take them for documents
    assert fi.make_manifest(images, gt, folder=gt, open_source=LocalRanges)["images"] == 8


def test_manifest_refuses_ground_truth_without_image(idnet):
    tmp, images, gt, content = idnet
    (images / "alb" / "positive" / "a1.png").unlink()
    with pytest.raises(fi.FetchError, match="no image for"):
        fi.make_manifest(images, gt, folder=gt, open_source=LocalRanges)
