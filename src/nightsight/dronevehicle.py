"""DroneVehicle -> degraded 320x256 YOLO-OBB dataset.

Raw layout (Hugging Face mirror McCheng/DroneVehicle, after unzipping):

    data/raw/train/{trainimg, trainimgr, trainlabel, trainlabelr}/<id>.{jpg,xml}
    data/raw/val/{valimg, valimgr, vallabel, vallabelr}/<id>.{jpg,xml}

`*img` is RGB, `*imgr` is infrared; each has its own label folder. Images are
840x712 with a 100 px white border around the real 640x512 frame. Labels are
4-point polygons in 840x712 pixel coordinates.

Output layout (Ultralytics finds labels by swapping /images/ for /labels/):

    <out>/rgb/{images,labels}/{train,val,test}/<id>.{jpg,txt}   degraded RGB
    <out>/ir/{images,labels}/{train,val,test}/<id>.{jpg,txt}    IR, resized only
    <out>/meta.csv                                               per-image metadata
    <out>/{rgb,ir}.yaml                                          Ultralytics data files
    <out>/kd_subset_{rgb,ir}.txt                                 darkest training pairs

Our splits: official val -> test; official train -> train + val, where val is
every 10th block of 100 consecutive ids (neighbouring ids come from the same
flight, so block-wise holding out limits near-duplicate leakage).
"""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from nightsight import CLASSES
from nightsight.degrade import (
    EVAL_PRESET,
    OUT_SIZE,
    encode_jpeg,
    mean_brightness,
    rng_for,
    sample_train_params,
    simulate_sensor,
)

BORDER = 100
FRAME_W, FRAME_H = 640, 512

ALIASES = {
    "car": "car",
    "truck": "truck",
    "truvk": "truck",
    "bus": "bus",
    "van": "van",
    "freight_car": "freight_car",
    "freight car": "freight_car",
    "feright_car": "freight_car",
    "feright car": "freight_car",
    "feright": "freight_car",
}

# Drop a box if clipping to the frame leaves less than this share of its area,
# or if what is left is smaller than MIN_AREA_PX at the output resolution.
MIN_KEPT_FRACTION = 0.5
MIN_AREA_PX = 4.0


@dataclass(frozen=True)
class Box:
    cls: int
    poly: np.ndarray  # (4, 2) float, x/y normalised to the cropped frame, in [0, 1]


def class_index(name: str) -> int:
    key = name.strip().lower()
    if key not in ALIASES:
        raise KeyError(f"unknown DroneVehicle class name: {name!r}")
    return CLASSES.index(ALIASES[key])


def _polygon_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _object_polygon(obj: ET.Element) -> np.ndarray | None:
    poly = obj.find("polygon")
    if poly is not None and poly.find("x1") is not None:
        pts = [(float(poly.findtext(f"x{i}")), float(poly.findtext(f"y{i}"))) for i in range(1, 5)]
        return np.array(pts, dtype=np.float64)
    bb = obj.find("bndbox")
    if bb is not None:
        x0, y0, x1, y1 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=np.float64)
    return None  # e.g. <point> annotations: no extent, skip


def parse_label(xml_text: str, skipped: list[str] | None = None) -> list[Box]:
    """Parse one DroneVehicle XML (either of the two layouts) into cropped, normalised boxes.

    Objects whose class name is not one of the five vehicle classes (e.g. '*')
    are skipped; their names are appended to `skipped` when it is given.
    """
    root = ET.fromstring(xml_text)
    out_w, out_h = OUT_SIZE
    boxes = []
    for obj in root.iter("object"):
        name = obj.findtext("name")
        pts = _object_polygon(obj)
        if name is None or pts is None:
            continue
        try:
            cls = class_index(name)
        except KeyError:
            if skipped is not None:
                skipped.append(name.strip())
            continue
        pts = pts - BORDER
        full = _polygon_area(pts)
        if full <= 0:
            continue
        clipped = np.stack([np.clip(pts[:, 0], 0, FRAME_W), np.clip(pts[:, 1], 0, FRAME_H)], axis=1)
        kept = _polygon_area(clipped)
        area_out = kept * (out_w / FRAME_W) * (out_h / FRAME_H)
        if kept / full < MIN_KEPT_FRACTION or area_out < MIN_AREA_PX:
            continue
        norm = clipped / np.array([FRAME_W, FRAME_H], dtype=np.float64)
        boxes.append(Box(cls, norm))
    return boxes


def yolo_obb_lines(boxes: list[Box]) -> str:
    """Ultralytics OBB format: `cls x1 y1 x2 y2 x3 y3 x4 y4`, normalised."""
    return "".join(f"{b.cls} " + " ".join(f"{v:.6f}" for v in b.poly.reshape(-1)) + "\n" for b in boxes)


def crop_border(img: np.ndarray) -> np.ndarray:
    return img[BORDER : BORDER + FRAME_H, BORDER : BORDER + FRAME_W]


def split_for(raw_split: str, image_id: str) -> str:
    if raw_split == "val":
        return "test"
    return "val" if (int(image_id) // 100) % 10 == 0 else "train"


@dataclass(frozen=True)
class Job:
    raw_root: str
    raw_split: str  # "train" or "val" (official names)
    image_id: str
    out_root: str
    seed: int


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def process_one(job: Job) -> dict:
    raw = Path(job.raw_root) / job.raw_split
    s = job.raw_split
    split = split_for(s, job.image_id)
    out = Path(job.out_root)

    rgb = crop_border(_read_rgb(raw / f"{s}img" / f"{job.image_id}.jpg"))
    ir = crop_border(_read_rgb(raw / f"{s}imgr" / f"{job.image_id}.jpg"))
    skipped: list[str] = []
    rgb_boxes = parse_label((raw / f"{s}label" / f"{job.image_id}.xml").read_text(encoding="utf-8"), skipped)
    ir_boxes = parse_label((raw / f"{s}labelr" / f"{job.image_id}.xml").read_text(encoding="utf-8"), skipped)

    brightness = mean_brightness(rgb)
    rng = rng_for(job.seed, f"{s}/{job.image_id}")
    params = sample_train_params(rng, brightness) if split == "train" else EVAL_PRESET
    rgb_out = encode_jpeg(simulate_sensor(rgb, params, rng), params.jpeg_quality)
    # The IR teacher sees a clean, resized frame: it stands for a good thermal camera.
    ir_out = encode_jpeg(cv2.resize(ir, OUT_SIZE, interpolation=cv2.INTER_AREA), 95)

    for mod, data, boxes in (("rgb", rgb_out, rgb_boxes), ("ir", ir_out, ir_boxes)):
        (out / mod / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / mod / "labels" / split).mkdir(parents=True, exist_ok=True)
        (out / mod / "images" / split / f"{job.image_id}.jpg").write_bytes(data)
        (out / mod / "labels" / split / f"{job.image_id}.txt").write_text(yolo_obb_lines(boxes))

    return {
        "id": job.image_id,
        "split": split,
        "brightness": round(brightness, 2),
        "n_rgb": len(rgb_boxes),
        "n_ir": len(ir_boxes),
        "skipped": "|".join(skipped),
        "params": json.dumps(params.as_dict()),
    }


def list_ids(raw_root: Path, raw_split: str) -> list[str]:
    """Ids that have all four files (RGB, IR and both labels). Incomplete pairs are skipped."""
    base = raw_root / raw_split
    s = raw_split
    sets = [
        {p.stem for p in (base / f"{s}{sub}").glob(f"*.{ext}")}
        for sub, ext in (("img", "jpg"), ("imgr", "jpg"), ("label", "xml"), ("labelr", "xml"))
    ]
    return sorted(set.intersection(*sets))


def write_yaml(out: Path, modality: str) -> None:
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / f"{modality}.yaml").write_text(
        f"# DroneVehicle, {modality.upper()}, 320x256, generated by `nightsight degrade`\n"
        f"path: {(out / modality).resolve()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names}\n"
    )


def write_kd_subset(out: Path, rows: list[dict], n: int) -> None:
    train = sorted((r for r in rows if r["split"] == "train"), key=lambda r: r["brightness"])[:n]
    for mod in ("rgb", "ir"):
        paths = [str((out / mod / "images" / "train" / f"{r['id']}.jpg").resolve()) for r in train]
        (out / f"kd_subset_{mod}.txt").write_text("\n".join(paths) + "\n")


def build(raw_root: Path, out: Path, seed: int = 0, workers: int = 8, limit: int | None = None, kd_size: int = 2000) -> list[dict]:
    jobs = []
    for raw_split in ("train", "val"):
        ids = list_ids(raw_root, raw_split)
        if limit:
            ids = ids[:limit]
        jobs += [Job(str(raw_root), raw_split, i, str(out), seed) for i in ids]
    if not jobs:
        raise FileNotFoundError(f"no images found under {raw_root}")

    out.mkdir(parents=True, exist_ok=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(process_one, jobs, chunksize=32))
    else:
        rows = [process_one(j) for j in jobs]

    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for mod in ("rgb", "ir"):
        write_yaml(out, mod)
    write_kd_subset(out, rows, kd_size)
    return rows
