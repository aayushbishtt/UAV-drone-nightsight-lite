import cv2
import numpy as np
import pytest
import torch

from nightsight.kd import KDConfig, PairedDataset, collate, cwd_loss, polys_to_xywhr, read_ids, train_kd

WEIGHTS = "weights/yolo11n-obb.pt"


def test_cwd_is_zero_for_identical_and_positive_otherwise():
    t = torch.randn(2, 8, 10, 12)
    assert cwd_loss(t.clone(), t).item() == pytest.approx(0.0, abs=1e-5)
    s = torch.randn(2, 8, 10, 12, requires_grad=True)
    loss = cwd_loss(s, t)
    assert loss.item() > 0
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()


def test_polys_to_xywhr_axis_aligned_box():
    # 64x32 px box centred at (160, 128) in a 320x256 frame.
    poly = np.array([[[128, 112], [192, 112], [192, 144], [128, 144]]], np.float32) / [320, 256]
    x, y, w, h, r = polys_to_xywhr(poly.astype(np.float32))[0]
    assert (x, y) == pytest.approx((0.5, 0.5), abs=1e-3)
    assert sorted([w * 320, h * 256]) == pytest.approx([32, 64], abs=1)


def _make_pairs(root, n=8, seed=0):
    rng = np.random.default_rng(seed)
    for mod in ("rgb", "ir"):
        (root / mod / "images" / "train").mkdir(parents=True)
        (root / mod / "labels" / "train").mkdir(parents=True)
    paths = []
    for i in range(n):
        img = np.clip(rng.normal(15, 6, (256, 320, 3)), 0, 255).astype(np.uint8)
        lines = []
        for _ in range(3):
            pts = cv2.boxPoints(((rng.uniform(50, 270), rng.uniform(50, 206)), (36, 16), rng.uniform(0, 180)))
            cv2.fillPoly(img, [pts.astype(np.int32)], (90, 90, 110))
            lines.append("0 " + " ".join(f"{v:.6f}" for v in (pts / [320, 256]).reshape(-1)))
        # Asymmetric marker so flips are detectable.
        img[5:15, 5:40] = 255
        for mod in ("rgb", "ir"):
            cv2.imwrite(str(root / mod / "images" / "train" / f"{i:05d}.jpg"), img)
            (root / mod / "labels" / "train" / f"{i:05d}.txt").write_text("\n".join(lines) + "\n")
        paths.append(str(root / "rgb" / "images" / "train" / f"{i:05d}.jpg"))
    subset = root / "subset.txt"
    subset.write_text("\n".join(paths) + "\n")
    return subset


def test_paired_dataset_flips_both_images_together(tmp_path):
    subset = _make_pairs(tmp_path)
    ds = PairedDataset(tmp_path, read_ids(subset), augment=True)
    for _ in range(10):
        rgb, ir, cls, boxes = ds[0]
        assert torch.equal(rgb, ir)
        assert boxes.shape == (3, 5) and cls.shape == (3,)
        assert ((boxes[:, :4] >= 0) & (boxes[:, :4] <= 1)).all()


def test_collate_builds_ultralytics_batch(tmp_path):
    subset = _make_pairs(tmp_path)
    ds = PairedDataset(tmp_path, read_ids(subset), augment=False)
    b = collate([ds[0], ds[1]])
    assert b["img"].shape == (2, 3, 256, 320) and b["ir"].shape == (2, 3, 256, 320)
    assert b["bboxes"].shape == (6, 5) and b["cls"].shape == (6, 1)
    assert b["batch_idx"].tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.smoke
def test_kd_training_runs_and_checkpoint_loads_in_ultralytics(tmp_path):
    from ultralytics import YOLO

    subset = _make_pairs(tmp_path / "ds")
    cfg = KDConfig(
        data_root=str(tmp_path / "ds"),
        subset=str(subset),
        student_weights=WEIGHTS,
        teacher_weights=WEIGHTS,  # any OBB model works as a feature source for this test
        out=str(tmp_path / "kd"),
        epochs=3,
        batch=4,
        workers=0,
        warmup_epochs=0,
    )
    ckpt = train_kd(cfg, device="cpu")
    log = (tmp_path / "kd" / "log.csv").read_text().strip().splitlines()
    assert len(log) == 4  # header + 3 epochs
    kd_values = [float(line.split(",")[3]) for line in log[1:]]
    assert all(np.isfinite(kd_values)) and kd_values[0] > 0

    res = YOLO(str(ckpt)).predict(str(tmp_path / "ds" / "rgb" / "images" / "train" / "00000.jpg"), imgsz=320, verbose=False)
    assert res[0].obb is not None
