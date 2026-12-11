"""Build the README result tables (markdown) from the JSON files in results/.

    uv run python scripts/make_tables.py > results/tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

R = Path("results")


def load(*names):
    out = {}
    for n in names:
        p = R / n
        if p.exists():
            out.update(json.loads(p.read_text()))
    return out


def fmt(x):
    return f"{x:.3f}"


def accuracy_table():
    ev = load("test_eval.json", "test_eval_int8_allops.json", "test_eval_int8_u8.json")
    rows = [
        ("Pretrained YOLO11n-OBB (DOTA), not fine-tuned", "weights/yolo11n-obb.pt", "PyTorch"),
        ("NightSight-Lite student", "models/student_fp32.onnx", "ONNX FP32"),
        ("NightSight-Lite student", "models/student_int8_u8_allops.onnx", "ONNX INT8, all ops"),
        ("NightSight-Lite student", "models/student_int8_u8.onnx", "ONNX INT8, Conv only"),
    ]
    size = {k: Path(k).stat().st_size / 1e6 for _, k, _ in rows if Path(k).exists()}
    lines = [
        "| Model | Format | Size | Any vehicle mAP50: all | day | **night** | 5-class mAP50: all | night | 5-class mAP50-95: all |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, key, fmt_name in rows:
        if key not in ev:
            continue
        a, c = ev[key]["agnostic"], ev[key]["classes"]
        five = (
            f"{fmt(c['all']['mAP50'])} | {fmt(c['night']['mAP50'])} | {fmt(c['all']['mAP50-95'])}"
            if "pretrained" not in name.lower()
            else "n/a | n/a | n/a"
        )
        lines.append(
            f"| {name} | {fmt_name} | {size.get(key, 0):.1f} MB | {fmt(a['all']['mAP50'])} | {fmt(a['day']['mAP50'])} | "
            f"**{fmt(a['night']['mAP50'])}** | {five} |"
        )
    n = next(iter(ev.values()))["classes"]
    lines.append("")
    lines.append(
        f"Test set: {n['all']['n_images']} frames ({n['day']['n_images']} real day, {n['night']['n_images']} real night). "
        "\"Any vehicle\" = class-agnostic mAP (the pretrained model predicts DOTA classes, so this is the only fair comparison for it)."
    )
    return "\n".join(lines)


def latency_table():
    lines = []
    for fname, title in (("bench_m4.json", "Apple M4 (MacBook Air, fanless)"), ("bench_xeon6230.json", "Intel Xeon Gold 6230 (Ruche CPU node, AVX-512 VNNI)")):
        p = R / fname
        if not p.exists():
            continue
        res = json.loads(p.read_text())
        m = res[0]["machine"]
        lines += [
            f"**{title}** · ONNX Runtime {m['onnxruntime']} · CPU execution provider · batch 1 · 256×320 input · "
            f"{res[0]['repeats']} sessions × {res[0]['runs']} timed runs (after warm-up)",
            "",
            "| Model | Size | Threads | p50 | p95 | spread of per-session p50 |",
            "|---|---|---|---|---|---|",
        ]
        for r in res:
            lines.append(
                f"| {Path(r['model']).name} | {r['size_mb']:.1f} MB | {r['threads']} | {r['p50_ms']:.2f} ms | {r['p95_ms']:.2f} ms | "
                f"{r['session_p50_min_ms']:.2f}–{r['session_p50_max_ms']:.2f} ms |"
            )
        lines.append("")
    return "\n".join(lines)


def kd_test_table():
    ev = load("test_eval_kd.json")
    if not ev:
        return ""
    import statistics as st

    groups = {}
    for k, v in ev.items():
        lam = Path(k).parent.name.split("_")[1][1:]
        groups.setdefault(lam, []).append(v["classes"])
    lines = ["| λ | seeds | test mAP50 all | test mAP50 day | test mAP50 night |", "|---|---|---|---|---|"]
    for lam in sorted(groups, key=float):
        cells = []
        for sub in ("all", "day", "night"):
            xs = [g[sub]["mAP50"] for g in groups[lam]]
            cells.append(f"{st.mean(xs):.3f} ± {st.stdev(xs):.3f}" if len(xs) > 1 else f"{xs[0]:.3f}")
        lines.append(f"| {lam} | {len(groups[lam])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def kd_table():
    lines = ["| λ (KD weight) | seeds | val mAP50 all | val mAP50 night |", "|---|---|---|---|"]
    runs = {}
    for d in sorted(Path("runs/ruche/kd").glob("student_l*")):
        f = d / "val.json"
        if not f.exists():
            continue
        lam = d.name.split("_")[1][1:]
        v = next(iter(json.loads(f.read_text()).values()))["classes"]
        runs.setdefault(lam, []).append((v["all"]["mAP50"], v["night"]["mAP50"]))
    import statistics as st

    for lam in sorted(runs, key=float):
        a = [x[0] for x in runs[lam]]
        n = [x[1] for x in runs[lam]]
        sd = lambda xs: f" ± {st.stdev(xs):.3f}" if len(xs) > 1 else ""  # noqa: E731
        lines.append(f"| {lam} | {len(a)} | {st.mean(a):.3f}{sd(a)} | {st.mean(n):.3f}{sd(n)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print("## Accuracy (test set)\n")
    print(accuracy_table())
    print("\n## Latency\n")
    print(latency_table())
    print("## Distillation sweep (validation set, 2,000 darkest training pairs)\n")
    print(kd_table())
    print("\n## Distillation, test set (scored once, after choosing lambda on validation)\n")
    print(kd_test_table())
