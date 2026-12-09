#!/usr/bin/env python
"""Download the IDNet images used by the competition (listed in images.sha256) from IDNet's Zenodo records.

    python idnet_gt/fetch_images.py --out IDNet [--templates alb,fin]

Only the images listed in ``images.sha256`` are downloaded: the script reads each
template's zip archive on Zenodo by byte ranges (its table of contents, then one
request per image or per group of nearby images), so the full archives
(2-45 GB each) are never downloaded. Every image is checked against its SHA-256
and written to ``<out>/<template>/positive/<name>.png``, the layout of
``train/`` and ``pseudo_test/``. Files already there with the right checksum are
skipped, so an interrupted run can simply be started again.

``images.sha256`` (``sha256sum`` format) lists the images; ``sources.json`` names
the Zenodo archive of each template and its top folder inside the zip. The
organizers write both from their copy of IDNet with:

    python idnet_gt/fetch_images.py manifest --images /path/to/IDNet [--gt idnet_gt]

Python 3.8+ standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST, SOURCES = "images.sha256", "sources.json"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
USER_AGENT = "kvrel-idnet-fetch/1.0"

# IDNet's Zenodo archives, one zip per template, in two published versions:
# January 2024 (the records linked from arXiv 2408.01690; top folder "fin" in
# Europe, "arizona_dl" in the US) and September 2024 (uppercase: "FIN", "AZ"). `manifest` picks, per
# template, the version whose images match the organizers' copy byte for byte.
ZENODO = "https://zenodo.org/api/records/{record}/files/{key}/content"
ARCHIVES = {
    "alb": [("10611634", "alb.zip"), ("13854897", "ALB.zip")],
    "esp": [("10611634", "esp.zip"), ("13852734", "ESP.zip")],
    "est": [("10611634", "est.zip"), ("13854897", "EST.zip")],
    "grc": [("10602369", "grc.zip"), ("13854938", "GRC.zip")],
    "srb": [("10602369", "srb.zip"), ("13852263", "SRB.zip")],
    "aze": [("10602369", "aze.zip"), ("13852263", "AZE.zip")],
    "fin": [("10602369", "fin.zip"), ("13852734", "FIN.zip")],
    "az": [("10573853", "az.zip"), ("13852757", "AZ.zip")],
    "nc": [("10573853", "nc.zip"), ("13855175", "NC.zip")],
    "rus": [("10570622", "rus.zip"), ("13854938", "RUS.zip")],
    "svk": [("10570622", "svk.zip"), ("13852734", "SVK.zip")],
    "lva": [("10570622", "lva.zip"), ("13852734", "LVA.zip")],
    "ca": [("10570622", "california.zip"), ("13854897", "CA.zip")],
    "pa": [("10574012", "pa.zip"), ("13855052", "PA.zip")],
    "nv": [("10574073", "nv.zip"), ("13855175", "NV.zip")],
    "wi": [("10574073", "wi.zip"), ("13852757", "WI.zip")],
    "ut": [("10574172", "ut.zip"), ("13852274", "UT.zip")],
    "sd": [("10574172", "sd.zip"), ("13852734", "SD.zip")],
    "wv": [("10574215", "wv.zip"), ("13854938", "WV.zip")],
    "dc": [("10574215", "dc.zip"), ("13852274", "DC.zip")],
}

GAP = 2 << 20        # images closer than this are fetched in one request
MAX_SPAN = 32 << 20  # ... as long as the request stays below this size
LOCAL_SLACK = 1024   # the local header's extra field may differ from the central one


class FetchError(Exception):
    pass


def _log(msg: str) -> None:
    print(f"[idnet] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# reading a remote zip by byte ranges
# --------------------------------------------------------------------------- #
class HttpRanges:
    """Byte ranges of one URL, with retries (Zenodo rate-limits guests: HTTP 429)."""

    def __init__(self, url: str, tries: int = 8):
        self.url, self.tries = url, tries
        with self._open(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def _open(self, req):
        req.add_header("User-Agent", USER_AGENT)
        for attempt in range(self.tries):
            try:
                return urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.tries - 1:
                    raise FetchError(f"{self.url}: HTTP {e.code}") from e
                wait = float(e.headers.get("Retry-After") or 0) or min(5 * 2 ** attempt, 120)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.tries - 1:
                    raise FetchError(f"{self.url}: {e}") from e
                wait = min(5 * 2 ** attempt, 120)
            _log(f"server busy, retrying in {wait:.0f} s")
            time.sleep(wait)
        raise FetchError(self.url)  # not reached

    def read(self, start: int, end: int) -> bytes:
        """Bytes [start, end)."""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with self._open(req) as r:
            data = r.read()
            if r.status != 206 or len(data) != end - start:
                raise FetchError(f"{self.url}: asked for {end - start} bytes, got {len(data)} "
                                 f"(HTTP {r.status})")
        return data


class _RangeFile(io.RawIOBase):
    """Just enough of a seekable file for zipfile to read the table of contents."""

    def __init__(self, src):
        self.src, self.pos = src, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        pos = {0: off, 1: self.pos + off, 2: self.src.size + off}[whence]
        if pos < 0:
            raise OSError("negative seek position")      # as a real file does; zipfile relies on it
        self.pos = pos
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.src.size - self.pos
        end = min(self.pos + n, self.src.size)
        if end <= self.pos:
            return b""
        data = self.src.read(self.pos, end)
        self.pos = end
        return data


def zip_members(src) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(_RangeFile(src)) as z:
        return {i.filename: i for i in z.infolist() if not i.is_dir()}


def _span(info: zipfile.ZipInfo) -> tuple[int, int]:
    start = info.header_offset
    return start, start + 30 + len(info.orig_filename.encode("utf-8")) + LOCAL_SLACK + info.compress_size


def _extract(blob: bytes, info: zipfile.ZipInfo) -> bytes:
    """One member from the bytes starting at its local header."""
    if blob[:4] != b"PK\x03\x04":
        raise FetchError(f"{info.filename}: no local header at offset {info.header_offset}")
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    raw = blob[30 + name_len + extra_len:30 + name_len + extra_len + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise FetchError(f"{info.filename}: unsupported compression {info.compress_type}")
    if len(data) != info.file_size or zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise FetchError(f"{info.filename}: damaged in transfer (size or CRC mismatch)")
    return data


def fetch_members(src, infos: list[zipfile.ZipInfo]):
    """Yield (info, bytes) for the members, grouping nearby ones into one request."""
    infos = sorted(infos, key=lambda i: i.header_offset)
    groups: list[list[zipfile.ZipInfo]] = []
    for info in infos:
        s, e = _span(info)
        if groups:
            g0, g_end = _span(groups[-1][0])[0], _span(groups[-1][-1])[1]
            if s - g_end <= GAP and e - g0 <= MAX_SPAN:
                groups[-1].append(info)
                continue
        groups.append([info])
    for group in groups:
        g0 = _span(group[0])[0]
        g_end = min(_span(group[-1])[1], src.size)
        blob = src.read(g0, g_end)
        for info in group:
            yield info, _extract(blob[info.header_offset - g0:], info)


# --------------------------------------------------------------------------- #
# manifest files
# --------------------------------------------------------------------------- #
def read_manifest(folder: Path) -> tuple[list[tuple[str, str]], dict]:
    missing = [n for n in (MANIFEST, SOURCES) if not (folder / n).is_file()]
    if missing:
        raise FetchError(f"{' and '.join(missing)} not found in {folder}: the image list comes "
                         f"with the ground truth (organizers: run the 'manifest' command first)")
    lines = (folder / MANIFEST).read_text(encoding="utf-8").splitlines()
    images = []
    for line in lines:
        if line.strip():
            digest, path = line.split(maxsplit=1)
            images.append((path.lstrip("*").strip(), digest.lower()))
    sources = json.loads((folder / SOURCES).read_text(encoding="utf-8"))
    return images, sources


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _member_name(path: str, folder: str) -> str:
    return folder + "/" + path.split("/", 1)[1]


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def fetch(out: Path, folder: Path = HERE, templates: list[str] | None = None,
          open_source=HttpRanges) -> dict[str, int]:
    images, sources = read_manifest(folder)
    by_tmpl: dict[str, list[tuple[str, str]]] = {}
    for path, digest in images:
        by_tmpl.setdefault(path.split("/", 1)[0], []).append((path, digest))
    unknown = sorted(set(templates or []) - set(by_tmpl))
    if unknown:
        raise FetchError(f"no images listed for {', '.join(unknown)}")
    counts = {"downloaded": 0, "already there": 0}
    for tmpl in sorted(templates or by_tmpl):
        todo = []
        for path, digest in by_tmpl[tmpl]:
            dest = out / path
            if dest.is_file() and _file_sha256(dest) == digest:
                counts["already there"] += 1
            else:
                todo.append((path, digest))
        if not todo:
            _log(f"{tmpl}: {len(by_tmpl[tmpl])} images already there")
            continue
        src_info = sources[tmpl]
        _log(f"{tmpl}: {len(todo)} images from {src_info['url']}")
        src = open_source(src_info["url"])
        members = zip_members(src)
        wanted = {}
        for path, digest in todo:
            name = _member_name(path, src_info["folder"])
            if name not in members:
                raise FetchError(f"{path}: not in the archive ({name})")
            wanted[name] = (path, digest)
        for n, (info, data) in enumerate(fetch_members(src, [members[k] for k in wanted]), 1):
            path, digest = wanted[info.filename]
            if _sha256(data) != digest:
                raise FetchError(f"{path}: SHA-256 differs from {MANIFEST}")
            dest = out / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            counts["downloaded"] += 1
            if n % 25 == 0 or n == len(wanted):
                _log(f"{tmpl}: {n}/{len(wanted)}")
    return counts


def _image_for(json_path: Path, gt_root: Path, images_root: Path) -> tuple[str, Path]:
    rel = json_path.relative_to(gt_root).with_suffix("")      # strips ".json" only
    for suffix in IMAGE_SUFFIXES:
        # not rel.with_suffix(): IDNet names contain dots ("generated.photos_v3_...")
        for cand in (images_root / rel.parent / (rel.name + suffix),
                     images_root / rel.parent / (rel.name + suffix.upper())):
            if cand.is_file():
                return cand.relative_to(images_root).as_posix(), cand
    raise FetchError(f"no image for {json_path} under {images_root}")


def make_manifest(images_root: Path, gt: Path | None = None, folder: Path = HERE,
                  open_source=HttpRanges) -> dict[str, int]:
    """List every image below `images_root` (<template>/.../<name>.<ext>) with its SHA-256,
    and find for each template the Zenodo archive holding exactly those bytes. With `gt`,
    first check that every ground-truth file (any depth) has its image there."""
    found: dict[str, tuple[Path, str]] = {}
    for path in sorted(images_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = path.relative_to(images_root).as_posix()
        if "/" not in rel or rel.split("/", 1)[0] not in ARCHIVES:
            raise FetchError(f"{path}: not below a known IDNet template folder")
        found[rel] = (path, "")
    if not found:
        raise FetchError(f"no images below {images_root}")
    if gt is not None:
        for js in sorted(gt.rglob("*.json")):
            if js.parent == gt:
                continue          # not a document: e.g. sources.json next to train/ and pseudo_test/
            parts = js.relative_to(gt).parts
            # ground truth sits at [<split>/]<template>/.../<name>.json; the images have no split folder
            for skip in (0, 1):
                if len(parts) - skip >= 2 and parts[skip] in ARCHIVES:
                    _image_for(js, gt.joinpath(*parts[:skip]), images_root)
                    break
            else:
                raise FetchError(f"{js}: not below a known IDNet template folder")
    found = {rel: (path, _file_sha256(path)) for rel, (path, _) in found.items()}
    by_tmpl: dict[str, list[str]] = {}
    for rel in found:
        by_tmpl.setdefault(rel.split("/", 1)[0], []).append(rel)
    sources = {}
    for tmpl, rels in sorted(by_tmpl.items()):
        mismatched = []
        for record, key in ARCHIVES[tmpl]:
            url = ZENODO.format(record=record, key=key)
            members = zip_members(open_source(url))
            # one region per zip, under a single top folder whose name varies:
            # "fin", "FIN", "arizona_dl", ...
            folders = sorted({m.split("/", 1)[0] for m in members})
            if len(folders) != 1:
                mismatched.append(f"{key}: expected one top folder, found {folders[:5]}")
                continue
            folder_name = folders[0]
            bad = []
            for rel in rels:
                info = members.get(_member_name(rel, folder_name))
                path = found[rel][0]
                if info is None or info.file_size != path.stat().st_size \
                        or info.CRC != zlib.crc32(path.read_bytes()) & 0xFFFFFFFF:
                    bad.append(rel)
            if not bad:
                sources[tmpl] = {"url": url, "record": record, "file": key, "folder": folder_name}
                _log(f"{tmpl}: {len(rels)} images match {key} (record {record})")
                break
            mismatched.append(f"{key}: {len(bad)} of {len(rels)} differ, e.g. {bad[0]}")
        else:
            raise FetchError(f"{tmpl}: no Zenodo archive holds these images ({'; '.join(mismatched)})")
    lines = [f"{found[rel][1]}  {rel}" for rel in sorted(found)]
    for name, text in ((MANIFEST, "\n".join(lines) + "\n"), (SOURCES, json.dumps(sources, indent=2) + "\n")):
        with open(folder / name, "w", encoding="utf-8", newline="\n") as f:   # sha256sum -c wants LF
            f.write(text)
    return {"images": len(found), "templates": len(sources)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd")
    p.add_argument("--out", type=Path, help="folder for the images (e.g. IDNet)")
    p.add_argument("--templates", help="comma list, e.g. alb,fin (default: all)")
    m = sub.add_parser("manifest", help="organizers: write images.sha256 and sources.json")
    m.add_argument("--images", type=Path, required=True,
                   help="the IDNet images drawn for the competition: <template>/positive/<name>.png")
    m.add_argument("--gt", type=Path, help="optional: check every ground-truth file has its image")
    a = p.parse_args(argv)
    try:
        if a.cmd == "manifest":
            res = make_manifest(a.images, a.gt)
            _log(f"wrote {MANIFEST} and {SOURCES}: {res['images']} images, {res['templates']} templates")
        else:
            if a.out is None:
                p.error("--out is required")
            tmpls = [t.strip() for t in a.templates.split(",")] if a.templates else None
            res = fetch(a.out, templates=tmpls)
            _log(f"done: {res['downloaded']} downloaded, {res['already there']} already there")
    except FetchError as e:
        _log(f"error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
