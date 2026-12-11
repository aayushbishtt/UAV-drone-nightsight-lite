"""Tiny overfit smoke test: 8 synthetic night frames, must be learnable in under a minute on the Mac.

Synthetic "vehicles" are bright rotated rectangles on a dark, noisy background,
labelled in the same YOLO-OBB format the real converter writes. If training,
the loss or the label format is broken, mAP stays near zero.

Run with:  uv run pytest -m smoke
"""

import cv2
import numpy as np
import pytest

from nightsight import CLASSES

pytestmark = pytest.mark.smoke


def _make_dataset(root, n=8, seed=0):
    rng = np.random.default_rng(seed)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    for i in range(n):
        img = np.clip(rng.normal(15, 6, (256, 320, 3)), 0, 255).astype(np.uint8)
        lines = []
        for _ in range(4):
            cx, cy = rng.uniform(40, 280), rng.uniform(40, 216)
            w, h, angle = rng.uniform(25, 40), rng.uniform(12, 18), rng.uniform(0, 180)
            pts = cv2.boxPoints(((cx, cy), (w, h), angle))
            cv2.fillPoly(img, [pts.astype(np.int32)], (90, 90, 110))
            norm = pts / [320, 256]
            lines.append("0 " + " ".join(f"{v:.6f}" for v in norm.reshape(-1)))
        for split in ("train", "val"):  # overfit: val == train
            cv2.imwrite(str(root / "images" / split / f"{i:03d}.jpg"), img)
            (root / "labels" / split / f"{i:03d}.txt").write_text("\n".join(lines) + "\n")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    return yaml


def test_tiny_overfit(tmp_path):
    from ultralytics import YOLO

    from nightsight.train import train

    data = _make_dataset(tmp_path / "ds")
    # 8 images, batch 4, 60 epochs = 120 gradient steps. The 5-class head starts
    # from scratch (DOTA has 15 classes), so it needs ~100+ steps to overfit.
    train(
        data,
        project=tmp_path / "runs",
        name="smoke",
        epochs=60,
        batch=4,
        workers=0,
        mosaic=0.0,
        close_mosaic=0,
        warmup_epochs=0,
        amp=False,
        deterministic=False,
        plots=False,
        val=False,
        verbose=False,
    )
    metrics = YOLO(str(tmp_path / "runs" / "smoke" / "weights" / "last.pt")).val(
        data=str(data), imgsz=320, batch=8, plots=False, verbose=False
    )
    map50 = metrics.results_dict["metrics/mAP50(B)"]
    assert map50 > 0.5, f"could not overfit 8 images: mAP50={map50:.3f}"
