"""Command-line interface."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _score(args: argparse.Namespace) -> int:
    from kvrel.scoring import METRICS, public_summary, score_directories

    report = score_directories(args.gt, args.pred)
    if args.public:
        # platform mode: overall rounded metrics only, nothing per template/document
        summary = public_summary(report)
        if args.out:
            Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary))
        return 0
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    c = report["counts"]
    print(f"documents: {c['documents']}  missing: {c['missing']}  invalid: {c['invalid']}"
          f"  unmatched prediction files: {c['unmatched_prediction_files']}")
    width = {m: max(12, len(m) + 2) for m in METRICS}
    header = f"{'template':<24}{'docs':>6}" + "".join(f"{m:>{width[m]}}" for m in METRICS)
    print(header)
    print("-" * len(header))
    for t, v in report["per_template"].items():
        print(f"{t:<24}{v['n_docs']:>6}" + "".join(f"{v[m]:>{width[m]}.4f}" for m in METRICS))
    print("-" * len(header))
    o = report["overall"]
    print(f"{'OVERALL':<24}{'':>6}" + "".join(f"{o[m]:>{width[m]}.4f}" for m in METRICS))
    print(f"\nR (ranking) = {o['R']:.4f}")
    return 0


def _ocr(args: argparse.Namespace) -> int:
    import time

    from kvrel.io import document_key, list_images, pair_documents
    from kvrel.ocr import DotsOcr, ocr_directory

    only = None
    if args.only_with_gt:                  # pair before loading the model: fail fast
        keys = [document_key(p, args.only_with_gt)
                for p in Path(args.only_with_gt).rglob("*.json")]
        only = pair_documents(keys, list_images(args.images, args.recursive), args.images,
                              "images").values()
        print(f"[kvrel] {len(only)} of {len(keys)} ground-truth documents have an image",
              file=sys.stderr)
    t0 = time.perf_counter()
    engine = DotsOcr(args.model_dir, max_tokens=args.max_tokens,
                     gpu_memory_utilization=args.gpu_memory_utilization)
    load_seconds = time.perf_counter() - t0
    with engine:
        stats = ocr_directory(args.images, args.out, engine, chunk=args.chunk,
                              keep_raw=not args.no_raw, recursive=args.recursive, only=only)
    stats["model_load_seconds"] = load_seconds
    print(json.dumps(stats, indent=2))
    return 0


def _relation_model(folder):
    """The relation model in ``folder``, or None (blocks only) if there is none."""
    if not folder:
        return None
    if not (Path(folder) / "meta.json").exists():
        print(f"[kvrel] no relation model in {folder}: predicting blocks only", file=sys.stderr)
        return None
    from kvrel.relations import RelationModel

    try:
        return RelationModel.load(folder)
    except Exception as exc:     # a broken model must not cost every output
        print(f"[kvrel] cannot load the relation model in {folder} ({exc}): "
              "predicting blocks only", file=sys.stderr)
        return None


def _predict(args: argparse.Namespace) -> int:
    import time

    from kvrel.ocr import DotsOcr
    from kvrel.predict import predict_directory

    t0 = time.perf_counter()
    # vLLM first: it starts its engine in a forked process, and a CUDA driver
    # already initialised in this process (xgboost can do that when it loads,
    # unnoticed by vLLM's check, which only looks at torch) breaks that fork
    engine = DotsOcr(args.model_dir, max_tokens=args.max_tokens,
                     gpu_memory_utilization=args.gpu_memory_utilization)
    relation_model = _relation_model(args.relation_model)
    load_seconds = time.perf_counter() - t0
    with engine:
        stats = predict_directory(args.input, args.output, engine, chunk=args.chunk,
                                  ocr_dir=args.ocr_dir, relation_model=relation_model)
    stats["model_load_seconds"] = load_seconds
    print(json.dumps(stats, indent=2), file=sys.stderr)
    return 0


def _blocks(args: argparse.Namespace) -> int:
    from kvrel.blocks import build_blocks, load_gray
    from kvrel.io import document_key, list_images, pair_documents, save_document
    from kvrel.ocr import load_ocr
    from kvrel.schema import Document

    ocr_paths = sorted(Path(args.ocr).rglob("*.json"))
    images = pair_documents([document_key(p, args.ocr) for p in ocr_paths],
                            list_images(args.images, recursive=True), args.images, "images")
    relation_model = _relation_model(args.relation_model)
    out = Path(args.out)
    n = 0
    for path in ocr_paths:
        width, height, boxes = load_ocr(path)
        key = document_key(path, args.ocr)
        img = images.get(key)
        gray = load_gray(img) if img is not None else None
        if gray is None and boxes:
            print(f"[kvrel] {key}: no readable image, blocks from the OCR boxes only",
                  file=sys.stderr)
        blocks = build_blocks(boxes, gray)
        relations = relation_model.predict(blocks) if relation_model is not None else []
        doc = Document(doc_id=path.stem, blocks=blocks, relations=relations,
                       width=width or None, height=height or None)
        target = out / path.relative_to(args.ocr)
        target.parent.mkdir(parents=True, exist_ok=True)
        save_document(doc, target)
        n += 1
    print(f"documents: {n} -> {out}")
    return 0


def _train(args: argparse.Namespace) -> int:
    from kvrel.train import train

    if (args.ocr is None) != (args.images is None):
        print("--ocr and --images go together", file=sys.stderr)
        return 2
    report = train(args.gt, args.out, ocr_dir=args.ocr, images_dir=args.images,
                   n_folds=args.folds, quick=args.quick)
    best = report["best"]
    print(json.dumps({"cv_R": round(best["R"], 4), "t_link": best["t_link"],
                      "t_cont": best["t_cont"], "xgb_params": best["params"],
                      "cv": report["folds"]}, indent=2))
    return 0


def _split_gt(args: argparse.Namespace) -> int:
    from kvrel.split import split_ground_truth

    test = [t.strip() for t in args.test.split(",") if t.strip()]
    counts = split_ground_truth(args.gt, args.out, test)
    for side, by_t in counts.items():
        print(f"{side}: {sum(by_t.values())} documents, {len(by_t)} templates -> "
              f"{Path(args.out) / side}")
        print("  " + "  ".join(f"{t} {n}" for t, n in sorted(by_t.items())))
    return 0


def _ocr_stats(args: argparse.Namespace) -> int:
    from kvrel.ocr import generation_summary, load_generation

    gens, caps = [], set()
    for path in sorted(Path(args.ocr).rglob("*.json")):
        g = load_generation(path)
        if g is not None:
            gens.append((path.relative_to(args.ocr).with_suffix("").as_posix(), g))
            caps.add(json.loads(path.read_text(encoding="utf-8"))["generation"].get("max_tokens"))
    cap = caps.pop() if len(caps) == 1 else sorted(caps, key=str)
    summary = generation_summary(gens, cap)
    summary["documents_with_counts"] = len(gens)
    print(json.dumps(summary, indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    from kvrel.serve import serve

    serve(args.model_dir, args.relation_model, host=args.host, port=args.port,
          max_tokens=args.max_tokens, max_batch=args.max_batch, max_wait=args.max_wait,
          gpu_memory_utilization=args.gpu_memory_utilization)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from kvrel.evaluate import evaluate

    stats = evaluate(args.api, args.images, args.out, concurrency=args.concurrency,
                     startup_timeout=args.startup_timeout,
                     request_timeout=args.request_timeout, only_with_gt=args.only_with_gt,
                     timings=args.timings)
    print(json.dumps(stats, indent=2), file=sys.stderr)
    return 0 if stats.get("ready") else 1


def _validate(args: argparse.Namespace) -> int:
    from kvrel.scoring import validate_directory

    res = validate_directory(args.pred, args.input, args.only_with_gt)
    print(f"valid: {len(res['ok'])}  missing: {len(res['missing'])}  invalid: {len(res['invalid'])}")
    for doc_id in res["missing"]:
        print(f"  missing  {doc_id}")
    for msg in res["invalid"]:
        print(f"  invalid  {msg}")
    return 0 if not res["missing"] and not res["invalid"] else 1


GPU_SHARE_ENV = "KVREL_GPU_MEMORY_UTILIZATION"
GPU_SHARE_HELP = (f"share of the GPU's memory vLLM takes (default 0.80, or ${GPU_SHARE_ENV}); "
                  "raise it on a GPU under 12 GB")


def _gpu_share_default() -> float:
    """vLLM's share of GPU memory: the environment can set it, so the image runs
    on smaller GPUs without a rebuild (the dots.ocr weights alone take 5.7 GiB)."""
    raw = os.environ.get(GPU_SHARE_ENV, "").strip()
    if not raw:
        return 0.80
    try:
        share = float(raw)
    except ValueError:
        raise SystemExit(f"{GPU_SHARE_ENV}={raw!r}: expected a number between 0 and 1")
    if not 0 < share <= 1:
        raise SystemExit(f"{GPU_SHARE_ENV}={raw!r}: expected a number between 0 and 1")
    return share


def main(argv: list[str] | None = None) -> int:
    gpu_share = _gpu_share_default()
    parser = argparse.ArgumentParser(prog="kvrel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sc = sub.add_parser("score", help="score a prediction directory against ground truth")
    sc.add_argument("--gt", required=True, help="directory of ground-truth JSON files")
    sc.add_argument("--pred", required=True, help="directory of prediction JSON files (same names)")
    sc.add_argument("--out", help="write the JSON report here")
    sc.add_argument("--public", action="store_true",
                    help="platform mode: only the overall R, detection and reading scores, 2 decimals")
    sc.set_defaults(func=_score)

    oc = sub.add_parser("ocr", help="run dots.ocr on a folder of images (GPU)")
    oc.add_argument("--images", required=True, help="folder of <document_id> images (jpg, png, tif, ...)")
    oc.add_argument("--out", required=True, help="folder for <document_id>.json OCR files")
    oc.add_argument("--model-dir", required=True, help="local dots.ocr weights (no periods in the name)")
    oc.add_argument("--max-tokens", type=int, default=4096, help="output cap per image")
    oc.add_argument("--chunk", type=int, default=32, help="images per vLLM batch")
    oc.add_argument("--gpu-memory-utilization", type=float, default=gpu_share, help=GPU_SHARE_HELP)
    oc.add_argument("--no-raw", action="store_true", help="do not keep the raw model output")
    oc.add_argument("--recursive", action="store_true",
                    help="also read sub-folders (the output mirrors them)")
    oc.add_argument("--only-with-gt", metavar="GT",
                    help="only the images that have a ground-truth file (same path below GT)")
    oc.set_defaults(func=_ocr)

    pr = sub.add_parser("predict", help="images -> competition JSON (the container entrypoint)")
    pr.add_argument("--input", default="/input", help="folder of <document_id> images (jpg, png, tif, ...)")
    pr.add_argument("--output", default="/output", help="folder for <document_id>.json predictions")
    pr.add_argument("--model-dir", default="/models/DotsOCR", help="local dots.ocr weights")
    pr.add_argument("--ocr-dir", help="also keep the OCR files here (debugging)")
    pr.add_argument("--relation-model", default="/models/kvrel",
                    help="trained relation model (blocks only if the folder has none)")
    pr.add_argument("--max-tokens", type=int, default=4096, help="OCR output cap per image")
    pr.add_argument("--chunk", type=int, default=32, help="images per vLLM batch")
    pr.add_argument("--gpu-memory-utilization", type=float, default=gpu_share, help=GPU_SHARE_HELP)
    pr.set_defaults(func=_predict)

    bl = sub.add_parser("blocks", help="OCR files + images -> predictions without the GPU")
    bl.add_argument("--ocr", required=True, help="folder of OCR files from 'kvrel ocr' or 'predict --ocr-dir'")
    bl.add_argument("--images", required=True, help="folder of the matching images")
    bl.add_argument("--out", required=True, help="folder for <document_id>.json")
    bl.add_argument("--relation-model", help="trained relation model (else blocks only)")
    bl.set_defaults(func=_blocks)

    tr = sub.add_parser("train", help="train and tune the relation model")
    tr.add_argument("--gt", required=True, help="ground-truth root (<gt>/<template>/<doc>.json)")
    tr.add_argument("--ocr", help="OCR files of the training images (train on builder blocks)")
    tr.add_argument("--images", help="the training images (with --ocr)")
    tr.add_argument("--out", required=True, help="folder for the trained model")
    tr.add_argument("--folds", type=int, default=5, help="cross-validation folds")
    tr.add_argument("--quick", action="store_true", help="one XGBoost setting instead of the grid")
    tr.set_defaults(func=_train)

    sp = sub.add_parser("split-gt", help="set whole templates aside as a pseudo-test set")
    sp.add_argument("--gt", required=True, help="ground-truth root (<gt>/<template>/...)")
    sp.add_argument("--test", required=True, help="comma-separated templates for the pseudo-test set")
    sp.add_argument("--out", required=True, help="writes <out>/train and <out>/pseudo_test")
    sp.set_defaults(func=_split_gt)

    st = sub.add_parser("ocr-stats", help="token use recorded in a folder of OCR files")
    st.add_argument("--ocr", required=True, help="folder of OCR files")
    st.set_defaults(func=_ocr_stats)

    sv = sub.add_parser("serve", help="the competition API around the baseline (GPU)")
    sv.add_argument("--model-dir", default="/models/DotsOCR", help="local dots.ocr weights")
    sv.add_argument("--relation-model", default="/models/kvrel",
                    help="trained relation model (blocks only if the folder has none)")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8001)
    sv.add_argument("--max-tokens", type=int, default=4096, help="OCR output cap per image")
    sv.add_argument("--max-batch", type=int, default=8,
                    help="requests run through the OCR model together")
    sv.add_argument("--max-wait", type=float, default=0.5,
                    help="seconds a request waits for others to fill its OCR batch")
    sv.add_argument("--gpu-memory-utilization", type=float, default=gpu_share, help=GPU_SHARE_HELP)
    sv.set_defaults(func=_serve)

    ev = sub.add_parser("evaluate", help="send a folder of images to a submission's API")
    ev.add_argument("--api", required=True, help="base URL, e.g. http://api:8001")
    ev.add_argument("--images", required=True,
                    help="folder of document images (sub-folders included)")
    ev.add_argument("--out", required=True, help="folder for the answers (<document_id>.json)")
    ev.add_argument("--concurrency", type=int, default=8, help="requests in flight")
    ev.add_argument("--startup-timeout", type=float, default=600,
                    help="seconds to wait for /ping/ (the model load)")
    ev.add_argument("--request-timeout", type=float, default=600, help="seconds per request")
    ev.add_argument("--only-with-gt", metavar="GT",
                    help="send only the images that have a ground-truth file under GT")
    ev.add_argument("--timings", metavar="CSV",
                    help="write one row per image: start, seconds, status")
    ev.set_defaults(func=_evaluate)

    va = sub.add_parser("validate", help="format check of an output folder")
    va.add_argument("--pred", required=True, help="output folder (<document_id>.json files)")
    va.add_argument("--input", help="input folder (sub-folders included): every <document_id> "
                    "image must have an output")
    va.add_argument("--only-with-gt", metavar="GT",
                    help="with --input: only the images that have a ground-truth file under GT")
    va.set_defaults(func=_validate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
