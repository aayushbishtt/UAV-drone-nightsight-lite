"""Four-panel demo: what the drone camera sees, what the model finds, what a thermal camera would show.

    +------------------------------+------------------------------+
    | 1. camera input (dark, 320x256, upscaled)                   |
    | 2. same frame + detections   | 3. thermal + ground truth    |
    |                              |    (not used by the model)   |
    | 4. live stats: runtime, FPS, p50/p95 latency, model size    |
    +------------------------------+------------------------------+

Keys: F = FP32 model, I = INT8 model, G = display gain on/off (viewing only),
SPACE = pause, Q / ESC = quit. With --record out.mp4 it renders every frame
to a video file instead of (or as well as) showing a window.
"""

from __future__ import annotations

import csv
import platform
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from nightsight import CLASSES
from nightsight.degrade import BRIGHT_THRESHOLD
from nightsight.quantize import load_rgb, preprocess

PANEL = (640, 512)  # each panel: 2x nearest-neighbour upscale of 320x256
COLORS = [(0, 255, 0), (255, 128, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)]  # RGB per class


@dataclass
class Detection:
    cls: int
    score: float
    poly: np.ndarray  # (4, 2) pixel coords in the 320x256 frame


def decode(output: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> list[Detection]:
    """Raw Ultralytics OBB head output (1, 4 + nc + 1, N) -> detections after rotated NMS."""
    import torch
    from ultralytics.utils.nms import non_max_suppression

    pred = torch.from_numpy(output)
    nc = pred.shape[1] - 5
    out = non_max_suppression(pred, conf, iou, nc=nc, rotated=True, max_det=300)[0].numpy()
    # rows: x, y, w, h, score, cls, angle
    dets = []
    for x, y, w, h, score, cls, angle in out:
        poly = cv2.boxPoints(((float(x), float(y)), (float(w), float(h)), float(np.degrees(angle))))
        dets.append(Detection(int(cls), float(score), poly))
    return dets


def read_polys(label_file: Path) -> list[tuple[int, np.ndarray]]:
    out = []
    for line in label_file.read_text().splitlines():
        v = line.split()
        if v:
            out.append((int(v[0]), np.array(v[1:], np.float32).reshape(4, 2) * [320, 256]))
    return out


def _up(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, PANEL, interpolation=cv2.INTER_NEAREST)


def _draw_polys(img: np.ndarray, polys, scale: float = 2.0, thickness: int = 2, labels: bool = False) -> None:
    for item in polys:
        cls, poly, score = (item.cls, item.poly, item.score) if isinstance(item, Detection) else (*item, None)
        pts = (poly * scale).astype(np.int32)
        cv2.polylines(img, [pts], True, COLORS[cls % len(COLORS)], thickness, cv2.LINE_AA)
        if labels and score is not None:
            x, y = pts[:, 0].min(), pts[:, 1].min() - 4
            name = CLASSES[cls] if cls < len(CLASSES) else str(cls)
            cv2.putText(img, f"{name} {score:.2f}", (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[cls % len(COLORS)], 1, cv2.LINE_AA)


def _title(img: np.ndarray, text: str, sub: str = "") -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], 46 if sub else 28), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)


def render(rgb, ir, gt_ir, dets, stats: dict, gain: float) -> np.ndarray:
    """Compose the 2x2 window (RGB order) from one frame and its results."""
    shown = np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    p1 = _up(shown)
    _title(p1, "1. Drone camera: 320x256 RGB, night", f"display gain x{gain:g} (viewing only)" if gain != 1 else "as the model sees it")
    p2 = _up(shown)
    _draw_polys(p2, dets, labels=True)
    _title(p2, f"2. NightSight-Lite detections: {len(dets)}", f"{stats['model']}")
    p3 = _up(ir)
    _draw_polys(p3, gt_ir, thickness=1)
    _title(p3, "3. Thermal camera + ground truth", "NOT used by the model: only for comparison")

    p4 = np.zeros((PANEL[1], PANEL[0], 3), np.uint8)
    _title(p4, "4. Live stats", "keys: F = FP32   I = INT8   G = gain   SPACE = pause   Q = quit")
    lines = [
        ("Model", stats["model"]),
        ("Precision", stats["precision"]),
        ("Size", f"{stats['size_mb']:.2f} MB"),
        ("Runtime", stats["runtime"]),
        ("Threads", str(stats["threads"])),
        ("Inference p50", f"{stats['p50']:.2f} ms"),
        ("Inference p95", f"{stats['p95']:.2f} ms"),
        ("Model FPS", f"{1000 / max(stats['p50'], 1e-6):.0f}"),
        ("Machine", stats["machine"]),
        ("Frame", f"{stats['frame']}  (brightness {stats['brightness']:.0f}/255)"),
    ]
    for i, (k, v) in enumerate(lines):
        y = 90 + i * 38
        cv2.putText(p4, k, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(p4, v, (230, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])


class Runner:
    def __init__(self, path: Path, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.path = path
        self.times: deque[float] = deque(maxlen=100)
        shape = [d if isinstance(d, int) else 1 for d in self.sess.get_inputs()[0].shape]
        for _ in range(10):  # warm-up runs are not timed
            self.sess.run(None, {self.name: np.zeros(shape, np.float32)})

    def __call__(self, x: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        out = self.sess.run(None, {self.name: x})[0]
        self.times.append((time.perf_counter() - t0) * 1000)
        return out


def frame_ids(data_root: Path, night_only: bool = True) -> list[tuple[str, float]]:
    rows = [r for r in csv.DictReader(open(data_root / "meta.csv")) if r["split"] == "test"]
    if night_only:
        rows = [r for r in rows if float(r["brightness"]) < BRIGHT_THRESHOLD]
    return [(r["id"], float(r["brightness"])) for r in sorted(rows, key=lambda r: r["id"])]


def run(
    fp32: Path,
    int8: Path | None,
    data_root: Path,
    threads: int = 4,
    conf: float = 0.3,
    fps: float = 8.0,
    record: Path | None = None,
    show: bool = True,
    max_frames: int | None = None,
    start_int8: bool = True,
) -> None:
    import onnxruntime as ort

    runners = {"FP32": Runner(fp32, threads)}
    if int8:
        runners["INT8"] = Runner(int8, threads)
    mode = "INT8" if (int8 and start_int8) else "FP32"
    gain, paused, i = 4.0, False, 0
    frames = frame_ids(data_root)[: max_frames or None]
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        import subprocess

        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    writer = None
    if record:
        record.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"mp4v"), fps, (PANEL[0] * 2, PANEL[1] * 2))

    while i < len(frames):
        image_id, brightness = frames[i]
        rgb = load_rgb(data_root / "rgb" / "images" / "test" / f"{image_id}.jpg")
        ir = load_rgb(data_root / "ir" / "images" / "test" / f"{image_id}.jpg")
        gt = read_polys(data_root / "ir" / "labels" / "test" / f"{image_id}.txt")
        r = runners[mode]
        dets = decode(r(preprocess(rgb)), conf=conf)
        t = np.array(r.times)
        stats = {
            "model": r.path.name,
            "precision": mode,
            "size_mb": r.path.stat().st_size / 1e6,
            "runtime": f"ONNX Runtime {ort.__version__} (CPU)",
            "threads": threads,
            "p50": float(np.median(t)),
            "p95": float(np.percentile(t, 95)),
            "machine": cpu,
            "frame": image_id,
            "brightness": brightness,
        }
        canvas = cv2.cvtColor(render(rgb, ir, gt, dets, stats, gain), cv2.COLOR_RGB2BGR)
        if writer:
            writer.write(canvas)
        if show:
            cv2.imshow("NightSight-Lite", canvas)
            key = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                mode = "FP32"
            elif key == ord("i") and "INT8" in runners:
                mode = "INT8"
            elif key == ord("g"):
                gain = 1.0 if gain != 1.0 else 4.0
            elif key == ord(" "):
                paused = not paused
        i += 1
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
