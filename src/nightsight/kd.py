"""Cross-modal knowledge distillation: infrared teacher -> low-light RGB student.

The teacher (trained by Ultralytics on IR frames + IR labels) is frozen. The
student sees the paired degraded RGB frame and learns from:

    L = L_det(student, RGB labels) + lambda * mean_l CWD(adapter_l(S_l), T_l)

where S_l / T_l are the neck features entering the detection head at
P3/P4/P5 (strides 8/16/32), adapter_l is a 1x1 conv that maps student channels
to teacher channels, and CWD is channel-wise distillation (Shu et al., ICCV
2021): each channel's spatial map is turned into a distribution with a softmax
at temperature tau, and the student matches the teacher with a KL divergence.

Both images go through the same flips, so the pairing survives augmentation
(Ultralytics' own mosaic/affine augmentation would break it, hence this loop).
With lambda = 0 the same loop gives the no-KD baseline, so the only difference
between the two students is the distillation term.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from nightsight import CLASSES

H, W = 256, 320


# ----------------------------------------------------------------------------- data


def _read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


def polys_to_xywhr(polys: np.ndarray) -> np.ndarray:
    """(N, 4, 2) normalised polygons -> (N, 5) Ultralytics xywhr (xywh normalised, r in radians)."""
    from ultralytics.utils.ops import xyxyxyxy2xywhr

    if len(polys) == 0:
        return np.zeros((0, 5), np.float32)
    px = polys * np.array([W, H], np.float32)
    rb = np.asarray(xyxyxyxy2xywhr(px.reshape(len(px), 8)), np.float32)
    rb[:, [0, 2]] /= W
    rb[:, [1, 3]] /= H
    return rb


class PairedDataset(Dataset):
    """Degraded RGB + clean IR training pairs with the RGB labels, from the `nightsight degrade` output."""

    def __init__(self, root: str | Path, ids: list[str], split: str = "train", augment: bool = True):
        self.root, self.ids, self.split, self.augment = Path(root), list(ids), split, augment

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        image_id = self.ids[i]
        rgb = _read(self.root / "rgb" / "images" / self.split / f"{image_id}.jpg")
        ir = _read(self.root / "ir" / "images" / self.split / f"{image_id}.jpg")
        lines = (self.root / "rgb" / "labels" / self.split / f"{image_id}.txt").read_text().split("\n")
        rows = np.array([[float(v) for v in ln.split()] for ln in lines if ln.strip()], np.float32).reshape(-1, 9)
        cls, polys = rows[:, 0], rows[:, 1:].reshape(-1, 4, 2).copy()

        if self.augment:
            rng = np.random.default_rng()
            if rng.random() < 0.5:  # horizontal flip
                rgb, ir = rgb[:, ::-1], ir[:, ::-1]
                polys[..., 0] = 1.0 - polys[..., 0]
            if rng.random() < 0.5:  # vertical flip (fine for top-down aerial views)
                rgb, ir = rgb[::-1], ir[::-1]
                polys[..., 1] = 1.0 - polys[..., 1]

        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float() / 255.0  # noqa: E731
        return to_t(rgb), to_t(ir), torch.from_numpy(cls), torch.from_numpy(polys_to_xywhr(polys))


def collate(items):
    rgb, ir, cls, boxes = zip(*items)
    idx = torch.cat([torch.full((len(c),), i, dtype=torch.float32) for i, c in enumerate(cls)])
    return {
        "img": torch.stack(rgb),
        "ir": torch.stack(ir),
        "batch_idx": idx,
        "cls": torch.cat(cls).view(-1, 1),
        "bboxes": torch.cat(boxes).view(-1, 5),
    }


def read_ids(subset_file: str | Path) -> list[str]:
    return [Path(line).stem for line in Path(subset_file).read_text().split() if line.strip()]


# ----------------------------------------------------------------------------- loss


def cwd_loss(s: torch.Tensor, t: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    """Channel-wise distillation: KL between per-channel spatial softmax maps, averaged over channels."""
    n, c, h, w = s.shape
    log_ps = F.log_softmax(s.reshape(n, c, h * w) / tau, dim=-1)
    pt = F.softmax(t.reshape(n, c, h * w) / tau, dim=-1)
    kl = (pt * (torch.log(pt + 1e-12) - log_ps)).sum(-1)  # (n, c)
    return kl.mean() * tau**2


class NeckFeatures:
    """Captures the list of feature maps entering the detection head (P3, P4, P5)."""

    def __init__(self, model: nn.Module):
        self.feats: list[torch.Tensor] = []
        self.handle = model.model[-1].register_forward_pre_hook(self._hook)

    def _hook(self, _module, args):
        self.feats = list(args[0])


# ----------------------------------------------------------------------------- models


def build_student(weights: str | Path, nc: int = len(CLASSES)) -> nn.Module:
    """YOLO11n-OBB with a fresh nc-class head, backbone/neck from pretrained weights (as Ultralytics does)."""
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import OBBModel, load_checkpoint

    pretrained, _ = load_checkpoint(str(weights))
    model = OBBModel(pretrained.yaml, nc=nc, verbose=False)
    model.load(pretrained, verbose=False)
    model.names = dict(enumerate(CLASSES[:nc]))
    model.args = get_cfg()  # loss gains (box, cls, dfl) are read from here
    return model


def load_teacher(weights: str | Path) -> nn.Module:
    from ultralytics.nn.tasks import load_checkpoint

    teacher, _ = load_checkpoint(str(weights))
    teacher = teacher.float().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


@torch.no_grad()
def channel_counts(model: nn.Module, device: str) -> list[int]:
    hook = NeckFeatures(model)
    was_training = model.training
    model.eval()
    model(torch.zeros(1, 3, H, W, device=device))
    model.train(was_training)
    hook.handle.remove()
    return [f.shape[1] for f in hook.feats]


# ----------------------------------------------------------------------------- training


@dataclass
class KDConfig:
    data_root: str
    subset: str  # file listing the training ids (e.g. kd_subset_rgb.txt)
    student_weights: str = "weights/yolo11n-obb.pt"
    teacher_weights: str | None = None  # None or lambda_kd == 0 -> plain student
    out: str = "runs/kd/student_kd"
    epochs: int = 60
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 5e-4
    warmup_epochs: float = 2.0
    lambda_kd: float = 2.0
    tau: float = 4.0
    workers: int = 8
    seed: int = 0
    max_steps: int | None = None  # for smoke tests


def save_checkpoint(student: nn.Module, cfg: KDConfig, epoch: int, path: Path, hook: NeckFeatures | None = None) -> None:
    """Write an Ultralytics-loadable checkpoint (YOLO(path).val(...) works on it)."""
    from ultralytics import __version__

    if hook is not None:
        hook.feats = []  # captured activations are not leaf tensors and cannot be deep-copied
    m = copy.deepcopy(student).float().eval()
    m.model[-1]._forward_pre_hooks.clear()  # the saved model must not depend on this module
    for p in m.parameters():
        p.requires_grad_(False)
    torch.save(
        {
            "epoch": epoch,
            "model": m,
            "train_args": {"task": "obb", "imgsz": W, "data": "", "kd": asdict(cfg)},
            "version": __version__,
        },
        path,
    )


def train_kd(cfg: KDConfig, device: str | None = None) -> Path:
    from nightsight.train import pick_device

    device = device or ("cuda" if pick_device() == "0" else pick_device())
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out = Path(cfg.out)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    use_kd = cfg.teacher_weights is not None and cfg.lambda_kd > 0
    student = build_student(cfg.student_weights).to(device).train()
    s_hook = NeckFeatures(student)
    params = list(student.parameters())
    if use_kd:
        teacher = load_teacher(cfg.teacher_weights).to(device)
        t_hook = NeckFeatures(teacher)
        s_ch, t_ch = channel_counts(student, device), channel_counts(teacher, device)
        adapters = nn.ModuleList(nn.Conv2d(a, b, 1) for a, b in zip(s_ch, t_ch)).to(device)
        params += list(adapters.parameters())

    ds = PairedDataset(cfg.data_root, read_ids(cfg.subset), "train", augment=True)
    g = torch.Generator().manual_seed(cfg.seed)
    dl = DataLoader(ds, batch_size=cfg.batch, shuffle=True, num_workers=cfg.workers, collate_fn=collate,
                    drop_last=True, generator=g, persistent_workers=cfg.workers > 0)

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(dl)
    total = cfg.epochs * steps_per_epoch
    warm = int(cfg.warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.99 + 0.01
    )
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    log = open(out / "log.csv", "a")
    log.write("epoch,step,det_loss,kd_loss,lr,seconds\n")
    step, t0 = 0, time.time()
    for epoch in range(cfg.epochs):
        sums = np.zeros(2)
        for batch in dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", enabled=amp):
                preds = student(batch["img"])
                det, _ = student.loss(batch, preds)
                # Ultralytics returns the per-component losses (box, cls, dfl, angle) times batch size.
                det = det.sum() / batch["img"].shape[0]
                kd = torch.zeros((), device=device)
                if use_kd:
                    with torch.no_grad():
                        teacher(batch["ir"])
                    kd = sum(cwd_loss(a(s.float()), t.float(), cfg.tau) for a, s, t in zip(adapters, s_hook.feats, t_hook.feats)) / 3
                loss = det + cfg.lambda_kd * kd
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += [det.item(), kd.item()]
            step += 1
            if cfg.max_steps and step >= cfg.max_steps:
                break
        n = max(1, min(steps_per_epoch, step - epoch * steps_per_epoch))
        log.write(f"{epoch},{step},{sums[0]/n:.4f},{sums[1]/n:.4f},{sched.get_last_lr()[0]:.2e},{time.time()-t0:.0f}\n")
        log.flush()
        print(f"epoch {epoch+1}/{cfg.epochs}  det {sums[0]/n:.3f}  kd {sums[1]/n:.4f}  {time.time()-t0:.0f}s", flush=True)
        save_checkpoint(student, cfg, epoch, out / "weights" / "last.pt", hook=s_hook)
        if cfg.max_steps and step >= cfg.max_steps:
            break
    log.close()
    return out / "weights" / "last.pt"
