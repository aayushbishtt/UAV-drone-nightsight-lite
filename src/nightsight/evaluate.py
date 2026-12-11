"""Accuracy on the degraded test set: all frames, real-day frames and real-night frames.

Day/night comes from each frame's mean RGB brightness in meta.csv (written by
`nightsight degrade`), using the same threshold as the degradation pipeline.
Test frames get no synthetic darkening, so "night" here is real night.

Metrics come from Ultralytics' OBB validator (rotated-box IoU), so .pt and
.onnx models (FP32 or INT8) are scored by exactly the same code.
"""

from __future__ import annotations

import csv
from pathlib import Path

from nightsight import CLASSES
from nightsight.degrade import BRIGHT_THRESHOLD

SUBSETS = ("all", "day", "night")


def write_subset_yamls(data_root: str | Path, modality: str = "rgb", split: str = "test") -> dict[str, tuple[Path, int]]:
    """Write {split}_{all,day,night}.txt lists and a data yaml for each.

    Returns {subset: (yaml_path, n_images)}. The lists use relative paths, so the
    dataset folder can be moved (e.g. to a compute node's local SSD).
    """
    root = Path(data_root).resolve()
    rows = [r for r in csv.DictReader(open(root / "meta.csv")) if r["split"] == split]
    groups = {
        "all": rows,
        "day": [r for r in rows if float(r["brightness"]) >= BRIGHT_THRESHOLD],
        "night": [r for r in rows if float(r["brightness"]) < BRIGHT_THRESHOLD],
    }
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    out = {}
    for name, group in groups.items():
        (root / modality / f"{split}_{name}.txt").write_text("".join(f"./images/{split}/{r['id']}.jpg\n" for r in group))
        y = root / f"{modality}_{split}_{name}.yaml"
        # Ultralytics evaluates the yaml's `test` entry when called with split="test".
        y.write_text(
            f"path: {root / modality}\ntrain: images/train\nval: images/val\ntest: {split}_{name}.txt\nnames:\n{names}\n"
        )
        out[name] = (y, len(group))
    return out


def evaluate(
    model: str | Path,
    data_root: str | Path,
    modality: str = "rgb",
    subsets: tuple[str, ...] = SUBSETS,
    class_agnostic: bool = False,
    split: str = "test",
) -> dict[str, dict[str, float]]:
    """Returns {subset: {"mAP50": ..., "mAP50-95": ..., "n_images": ...}} for split "test" or "val"."""
    from ultralytics import YOLO

    yamls = write_subset_yamls(data_root, modality, split)
    is_onnx = str(model).endswith(".onnx")
    results = {}
    for name in subsets:
        data, n = yamls[name]
        r = YOLO(str(model), task="obb").val(
            data=str(data),
            split="test",
            imgsz=320,
            batch=1 if is_onnx else 32,
            single_cls=class_agnostic,
            plots=False,
            verbose=False,
            save_json=False,
        )
        results[name] = {
            "mAP50": round(float(r.results_dict["metrics/mAP50(B)"]), 4),
            "mAP50-95": round(float(r.results_dict["metrics/mAP50-95(B)"]), 4),
            "n_images": n,
        }
    return results
