"""Quantization and benchmark on a tiny conv net (no Ultralytics weights needed)."""

import cv2
import numpy as np
import pytest
import torch

from nightsight.bench import bench_model, machine_info
from nightsight.quantize import preprocess, quantize_int8


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, 2, 1), torch.nn.SiLU(), torch.nn.Conv2d(8, 16, 3, 2, 1), torch.nn.SiLU()
        )
        self.out = torch.nn.Conv2d(16, 4, 1)

    def forward(self, x):
        return self.out(self.body(x))


@pytest.fixture
def tiny_onnx(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "tiny.onnx"
    torch.onnx.export(Tiny().eval(), torch.rand(1, 3, 256, 320), str(path), input_names=["images"], opset_version=17, dynamo=False)
    return path


@pytest.fixture
def calib_images(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(8):
        p = tmp_path / f"c{i}.jpg"
        cv2.imwrite(str(p), rng.integers(0, 255, (256, 320, 3), dtype=np.uint8))
        paths.append(p)
    return paths


def test_preprocess_layout():
    x = preprocess(np.full((256, 320, 3), 255, np.uint8))
    assert x.shape == (1, 3, 256, 320) and x.dtype == np.float32 and x.max() == 1.0


def test_quantize_produces_qdq_model_close_to_fp32(tiny_onnx, calib_images, tmp_path):
    import onnx
    import onnxruntime as ort

    q = quantize_int8(tiny_onnx, tmp_path / "tiny_int8.onnx", calib_images, keep_head_fp32=False)
    ops = {n.op_type for n in onnx.load(str(q)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops

    x = preprocess(cv2.imread(str(calib_images[0]))[..., ::-1].copy())
    ref = ort.InferenceSession(str(tiny_onnx)).run(None, {"images": x})[0]
    out = ort.InferenceSession(str(q)).run(None, {"images": x})[0]
    rel = np.abs(out - ref).mean() / (np.abs(ref).mean() + 1e-9)
    assert rel < 0.1, f"INT8 output too far from FP32: relative error {rel:.3f}"


def test_bench_reports_stats_and_machine(tiny_onnx):
    r = bench_model(tiny_onnx, threads=1, runs=10, warmup=2, repeats=2)
    assert 0 < r.p50_ms <= r.p95_ms
    assert r.session_p50_min_ms <= r.session_p50_max_ms
    assert r.machine["onnxruntime"] and r.threads == 1
    assert "onnxruntime" in machine_info()
