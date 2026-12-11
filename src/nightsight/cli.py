"""Command-line entry point: `nightsight <command> ...`."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _cmd_extract(args: argparse.Namespace) -> int:
    from nightsight.extract import safe_extract

    for archive in args.archives:
        t0 = time.perf_counter()
        bad = safe_extract(archive, args.dest)
        print(f"{archive}: extracted in {time.perf_counter() - t0:.0f}s, {len(bad)} damaged entries skipped")
        for name in bad:
            print(f"  damaged: {name}")
    return 0


def _cmd_degrade(args: argparse.Namespace) -> int:
    from collections import Counter

    from nightsight.dronevehicle import build

    t0 = time.perf_counter()
    rows = build(Path(args.raw), Path(args.out), seed=args.seed, workers=args.workers, limit=args.limit, kd_size=args.kd_size)
    counts = Counter(r["split"] for r in rows)
    boxes = sum(r["n_rgb"] for r in rows)
    print(f"wrote {len(rows)} image pairs {dict(counts)}, {boxes} RGB boxes, in {time.perf_counter() - t0:.0f}s -> {args.out}")
    skipped = Counter(name for r in rows for name in r["skipped"].split("|") if name)
    if skipped:
        print(f"skipped objects with unknown class names: {dict(skipped)}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from nightsight.train import train

    overrides = {k: v for k, v in dict(epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, workers=args.workers).items() if v is not None}
    train(args.data, model=args.model, project=args.project, name=args.name, resume=args.resume, **overrides)
    return 0


def _cmd_kd(args: argparse.Namespace) -> int:
    from nightsight.kd import KDConfig, train_kd

    cfg = KDConfig(
        data_root=args.data_root, subset=args.subset, student_weights=args.student, teacher_weights=args.teacher,
        out=args.out, epochs=args.epochs, batch=args.batch, lr=args.lr, lambda_kd=args.lambda_kd, tau=args.tau,
        workers=args.workers, seed=args.seed,
    )
    print(train_kd(cfg))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import json

    from nightsight.evaluate import evaluate

    res = {}
    for model in args.models:
        res[model] = {"classes": evaluate(model, args.data_root, args.modality, split=args.split)}
        if args.agnostic:
            res[model]["agnostic"] = evaluate(model, args.data_root, args.modality, class_agnostic=True, split=args.split)
        print(model, json.dumps(res[model]), flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from nightsight.quantize import export_onnx

    print(export_onnx(args.weights, args.out))
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    import random

    from nightsight.quantize import quantize_int8

    images = sorted(Path(args.calib_dir).glob("*.jpg"))
    random.Random(0).shuffle(images)
    out = quantize_int8(args.model, args.out, images[: args.n_calib], keep_head_fp32=not args.full_int8,
                        signed_activations=not args.unsigned, op_types=None if args.all_ops else ("Conv", "MatMul"))
    print(out)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from nightsight.bench import bench_model, save

    results = []
    for model in args.models:
        for t in args.threads:
            r = bench_model(model, threads=t, runs=args.runs, warmup=args.warmup, repeats=args.repeats)
            print(r.row(), flush=True)
            results.append(r)
    print("machine:", results[0].machine)
    if args.json:
        save(results, args.json)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from nightsight.demo import run

    run(Path(args.fp32), Path(args.int8) if args.int8 else None, Path(args.data_root), threads=args.threads,
        conf=args.conf, fps=args.fps, record=Path(args.record) if args.record else None, show=not args.no_window,
        max_frames=args.max_frames)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nightsight", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("extract", help="unzip archives, skipping damaged entries")
    e.add_argument("archives", nargs="+")
    e.add_argument("--dest", default="data/raw")
    e.set_defaults(func=_cmd_extract)

    d = sub.add_parser("degrade", help="build the degraded 320x256 DroneVehicle dataset")
    d.add_argument("--raw", default="data/raw", help="folder holding the unzipped train/ and val/")
    d.add_argument("--out", default="data/processed/dv320")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    d.add_argument("--limit", type=int, default=None, help="only the first N ids per split (for quick tries)")
    d.add_argument("--kd-size", type=int, default=2000, help="number of darkest training pairs for the KD subset")
    d.set_defaults(func=_cmd_degrade)

    t = sub.add_parser("train", help="train or resume a detector with Ultralytics")
    t.add_argument("--data", required=True, help="Ultralytics data yaml")
    t.add_argument("--model", default="yolo11n-obb.pt")
    t.add_argument("--project", default="runs/train")
    t.add_argument("--name", default="student")
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch", type=int)
    t.add_argument("--imgsz", type=int)
    t.add_argument("--workers", type=int)
    t.add_argument("--resume", action="store_true", help="continue from <project>/<name>/weights/last.pt")
    t.set_defaults(func=_cmd_train)

    k = sub.add_parser("kd", help="train a student with (or, with --lambda-kd 0, without) IR-teacher distillation")
    k.add_argument("--data-root", required=True, help="output folder of `nightsight degrade`")
    k.add_argument("--subset", required=True, help="file listing training ids, e.g. <data-root>/kd_subset_rgb.txt")
    k.add_argument("--student", default="weights/yolo11n-obb.pt")
    k.add_argument("--teacher", default=None, help="IR teacher checkpoint (best.pt)")
    k.add_argument("--out", default="runs/kd/student")
    k.add_argument("--epochs", type=int, default=60)
    k.add_argument("--batch", type=int, default=32)
    k.add_argument("--lr", type=float, default=1e-3)
    k.add_argument("--lambda-kd", type=float, default=10.0)
    k.add_argument("--tau", type=float, default=4.0)
    k.add_argument("--workers", type=int, default=8)
    k.add_argument("--seed", type=int, default=0)
    k.set_defaults(func=_cmd_kd)

    v = sub.add_parser("eval", help="mAP on the degraded test set: all / real day / real night")
    v.add_argument("models", nargs="+", help=".pt or .onnx files")
    v.add_argument("--data-root", default="data/processed/dv320")
    v.add_argument("--modality", default="rgb")
    v.add_argument("--split", default="test", choices=["test", "val"])
    v.add_argument("--agnostic", action="store_true", help="also report class-agnostic (any vehicle) mAP")
    v.add_argument("--json", default=None)
    v.set_defaults(func=_cmd_eval)

    x = sub.add_parser("export", help="export a .pt to static 256x320 FP32 ONNX")
    x.add_argument("weights")
    x.add_argument("--out", default=None)
    x.set_defaults(func=_cmd_export)

    q = sub.add_parser("quantize", help="ONNX Runtime static INT8 (QDQ) quantization")
    q.add_argument("model")
    q.add_argument("--out", required=True)
    q.add_argument("--calib-dir", default="data/processed/dv320/rgb/images/train")
    q.add_argument("--n-calib", type=int, default=200)
    q.add_argument("--all-ops", action="store_true", help="quantize SiLU/Add/Concat too, not just Conv/MatMul")
    q.add_argument("--full-int8", action="store_true", help="also quantize the head's output convolutions")
    q.add_argument("--unsigned", action="store_true", help="UINT8 activations (U8S8): ONNX Runtime's fast path on x86 VNNI")
    q.set_defaults(func=_cmd_quantize)

    b = sub.add_parser("bench", help="CPU latency with ONNX Runtime (median, p95, spread)")
    b.add_argument("models", nargs="+")
    b.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    b.add_argument("--runs", type=int, default=300)
    b.add_argument("--warmup", type=int, default=30)
    b.add_argument("--repeats", type=int, default=5)
    b.add_argument("--json", default=None)
    b.set_defaults(func=_cmd_bench)

    m = sub.add_parser("demo", help="four-panel night demo (F/I switch FP32/INT8)")
    m.add_argument("--fp32", default="models/student_fp32.onnx")
    m.add_argument("--int8", default="models/student_int8.onnx")
    m.add_argument("--data-root", default="data/processed/dv320")
    m.add_argument("--threads", type=int, default=4)
    m.add_argument("--conf", type=float, default=0.3)
    m.add_argument("--fps", type=float, default=8.0)
    m.add_argument("--record", default=None, help="also write the frames to this .mp4")
    m.add_argument("--no-window", action="store_true", help="only record, no window")
    m.add_argument("--max-frames", type=int, default=None)
    m.set_defaults(func=_cmd_demo)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
