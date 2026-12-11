"""Seedable low-light, low-resolution camera simulation.

Pipeline (all photometric steps happen in linear light):

    sRGB -> linear -> darken (exposure x) -> optical blur -> downsample
         -> Poisson-Gaussian sensor noise -> sRGB -> 8-bit -> JPEG

Every random draw comes from a generator derived from (seed, key), where key
is usually the image id, so the same image always gets the same degradation
no matter the order or the number of worker processes.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

OUT_SIZE = (320, 256)  # (width, height)

# Images whose mean luma (0-255) is at or above this count as "bright" and get
# synthetic darkening during training. Real night images are left as they are.
BRIGHT_THRESHOLD = 60.0


@dataclass(frozen=True)
class DegradeParams:
    exposure: float  # multiplier in linear light; 1.0 = unchanged
    blur_sigma: float  # Gaussian sigma in input pixels; 0 = no blur
    full_well: float  # photons collected at full white; lower = more shot noise
    read_noise: float  # std of additive Gaussian noise, linear [0, 1] units
    jpeg_quality: int  # 1-100; 100 = no JPEG step

    def as_dict(self) -> dict:
        return asdict(self)


# Fixed preset for val/test: camera effects only, no synthetic darkening.
EVAL_PRESET = DegradeParams(exposure=1.0, blur_sigma=0.8, full_well=1000.0, read_noise=0.004, jpeg_quality=60)

# Parameters that leave the image unchanged apart from resizing (for tests and figures).
IDENTITY = DegradeParams(exposure=1.0, blur_sigma=0.0, full_well=math.inf, read_noise=0.0, jpeg_quality=100)


def rng_for(seed: int, key: str) -> np.random.Generator:
    """A generator that depends only on (seed, key)."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def sample_train_params(rng: np.random.Generator, brightness: float) -> DegradeParams:
    """Random training parameters. Only bright images are darkened."""
    exposure = _log_uniform(rng, 1 / 16, 1 / 2) if brightness >= BRIGHT_THRESHOLD else 1.0
    return DegradeParams(
        exposure=exposure,
        blur_sigma=float(rng.uniform(0.3, 1.2)),
        full_well=_log_uniform(rng, 300.0, 3000.0),
        read_noise=float(rng.uniform(0.001, 0.008)),
        jpeg_quality=int(rng.integers(40, 91)),
    )


def mean_brightness(img_rgb: np.ndarray) -> float:
    """Mean luma (0-255) of an 8-bit RGB image."""
    return float(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).mean())


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def simulate_sensor(
    img_rgb: np.ndarray,
    params: DegradeParams,
    rng: np.random.Generator,
    out_size: tuple[int, int] = OUT_SIZE,
) -> np.ndarray:
    """Every step except JPEG. Returns 8-bit RGB at out_size (w, h)."""
    if img_rgb.dtype != np.uint8 or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {img_rgb.shape} {img_rgb.dtype}")

    lin = srgb_to_linear(img_rgb.astype(np.float32) / 255.0).astype(np.float32)
    lin *= params.exposure

    if params.blur_sigma > 0:
        lin = cv2.GaussianBlur(lin, (0, 0), params.blur_sigma)

    lin = cv2.resize(lin, out_size, interpolation=cv2.INTER_AREA)

    if math.isfinite(params.full_well):
        lin = rng.poisson(np.clip(lin, 0, None) * params.full_well).astype(np.float32) / params.full_well
    if params.read_noise > 0:
        lin = lin + rng.normal(0.0, params.read_noise, lin.shape).astype(np.float32)

    return np.round(linear_to_srgb(lin) * 255.0).astype(np.uint8)


def encode_jpeg(img_rgb: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degrade(
    img_rgb: np.ndarray,
    params: DegradeParams,
    rng: np.random.Generator,
    out_size: tuple[int, int] = OUT_SIZE,
) -> np.ndarray:
    """Full camera simulation on an 8-bit RGB image. Returns 8-bit RGB at out_size (w, h)."""
    out = simulate_sensor(img_rgb, params, rng, out_size)
    if params.jpeg_quality < 100:
        out = decode_jpeg(encode_jpeg(out, params.jpeg_quality))
    return out
