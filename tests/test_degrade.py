import math

import numpy as np
import pytest

from nightsight.degrade import (
    BRIGHT_THRESHOLD,
    EVAL_PRESET,
    IDENTITY,
    DegradeParams,
    degrade,
    linear_to_srgb,
    mean_brightness,
    rng_for,
    sample_train_params,
    srgb_to_linear,
)


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    # Smooth gradient plus texture, 640x512 like a cropped DroneVehicle frame.
    y, x = np.mgrid[0:512, 0:640]
    base = (x / 640 * 200 + 30)[..., None].repeat(3, axis=2)
    return np.clip(base + rng.normal(0, 10, base.shape), 0, 255).astype(np.uint8)


def test_output_shape_and_dtype(image):
    out = degrade(image, EVAL_PRESET, rng_for(0, "a"))
    assert out.shape == (256, 320, 3)
    assert out.dtype == np.uint8


def test_same_seed_and_key_is_deterministic(image):
    p = sample_train_params(rng_for(1, "img1"), brightness=120)
    a = degrade(image, p, rng_for(1, "img1"))
    b = degrade(image, p, rng_for(1, "img1"))
    assert np.array_equal(a, b)


def test_different_key_gives_different_noise(image):
    a = degrade(image, EVAL_PRESET, rng_for(1, "img1"))
    b = degrade(image, EVAL_PRESET, rng_for(1, "img2"))
    assert not np.array_equal(a, b)


def test_identity_params_match_plain_area_resize(image):
    import cv2

    out = degrade(image, IDENTITY, rng_for(0, "a")).astype(int)
    ref = cv2.resize(image, (320, 256), interpolation=cv2.INTER_AREA).astype(int)
    # Resizing happens in linear light, so allow a small gamma-related difference.
    assert np.abs(out - ref).mean() < 2.0


def test_darkening_scales_linear_light(image):
    p = DegradeParams(exposure=0.25, blur_sigma=0, full_well=math.inf, read_noise=0, jpeg_quality=100)
    dark = degrade(image, p, rng_for(0, "a"))
    ref = degrade(image, IDENTITY, rng_for(0, "a"))
    ratio = srgb_to_linear(dark / 255.0).mean() / srgb_to_linear(ref / 255.0).mean()
    assert ratio == pytest.approx(0.25, rel=0.05)


def test_lower_full_well_means_more_noise():
    flat = np.full((512, 640, 3), 60, np.uint8)
    base = dict(exposure=1.0, blur_sigma=0, read_noise=0, jpeg_quality=100)
    noisy = degrade(flat, DegradeParams(full_well=100, **base), rng_for(0, "a"))
    clean = degrade(flat, DegradeParams(full_well=10000, **base), rng_for(0, "a"))
    assert noisy.std() > 2 * clean.std()


def test_only_bright_images_are_darkened():
    for i in range(50):
        dark = sample_train_params(rng_for(0, f"d{i}"), brightness=BRIGHT_THRESHOLD - 1)
        bright = sample_train_params(rng_for(0, f"b{i}"), brightness=BRIGHT_THRESHOLD + 1)
        assert dark.exposure == 1.0
        assert 1 / 16 <= bright.exposure <= 1 / 2
        assert 40 <= bright.jpeg_quality <= 90


def test_srgb_round_trip():
    x = np.linspace(0, 1, 101)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-6)


def test_mean_brightness():
    assert mean_brightness(np.full((4, 4, 3), 100, np.uint8)) == pytest.approx(100, abs=1)


def test_rejects_non_rgb_uint8():
    with pytest.raises(ValueError):
        degrade(np.zeros((10, 10), np.uint8), EVAL_PRESET, rng_for(0, "a"))
