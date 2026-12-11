"""Thin wrapper around Ultralytics training, so Mac (MPS/CPU) and Ruche (CUDA) runs use the same settings."""

from __future__ import annotations

from pathlib import Path

DEFAULTS = dict(
    imgsz=320,  # images are 320x256; Ultralytics letterboxes them into 320x320
    epochs=60,
    batch=64,
    patience=20,
    seed=0,
    deterministic=True,
    cos_lr=True,
    close_mosaic=10,
    plots=True,
)


def pick_device() -> str:
    """CUDA if present (Ruche), else Apple MPS (Mac), else CPU."""
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(
    data: str | Path,
    model: str = "yolo11n-obb.pt",
    project: str | Path = "runs/train",
    name: str = "student",
    resume: bool = False,
    **overrides,
):
    """Train (or resume) a model. Returns the Ultralytics results object."""
    from ultralytics import YOLO

    if resume:
        last = Path(project) / name / "weights" / "last.pt"
        return YOLO(str(last)).train(resume=True)

    cfg = {**DEFAULTS, "device": pick_device(), **overrides}
    return YOLO(model).train(data=str(data), project=str(Path(project).resolve()), name=name, exist_ok=True, **cfg)
