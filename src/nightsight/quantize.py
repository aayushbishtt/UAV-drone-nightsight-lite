"""ONNX export and ONNX Runtime static INT8 quantization (QDQ format).

INT8 weights (per-channel) and INT8 activations, calibrated on real degraded
training frames. The detection head's final 1x1 convolutions (box, class and
angle outputs) can be kept in FP32: they are tiny, cost almost nothing, and
are the layers most sensitive to quantization error.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

INPUT_HW = (256, 320)


def preprocess(img_rgb: np.ndarray, hw: tuple[int, int] = INPUT_HW) -> np.ndarray:
    """8-bit RGB HxWx3 -> float32 1x3xHxW in [0, 1], as Ultralytics does (no letterbox needed at 320x256)."""
    if img_rgb.shape[:2] != hw:
        img_rgb = cv2.resize(img_rgb, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img_rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def load_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def export_onnx(weights: str | Path, out: str | Path | None = None, hw: tuple[int, int] = INPUT_HW) -> Path:
    """Export an Ultralytics .pt to a static-shape FP32 ONNX file (raw head output, NMS done outside)."""
    from ultralytics import YOLO

    f = Path(YOLO(str(weights)).export(format="onnx", imgsz=hw, opset=17, simplify=True, dynamic=False, nms=False))
    if out is not None and Path(out) != f:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        f = f.replace(out)
    return f


class ImageReader:
    """Feeds calibration images to the ONNX Runtime quantizer."""

    def __init__(self, paths: list[str | Path], input_name: str, hw: tuple[int, int] = INPUT_HW):
        self._it = iter(paths)
        self._name = input_name
        self._hw = hw

    def get_next(self):
        p = next(self._it, None)
        return None if p is None else {self._name: preprocess(load_rgb(p), self._hw)}


def head_output_convs(model_path: str | Path) -> list[str]:
    """Names of the convolutions that directly produce the head's box/class/angle maps.

    Every hidden Ultralytics Conv block is Conv -> SiLU (exported as Sigmoid + Mul).
    The output layers of the cv2/cv3/cv4 branches, and the DFL conv, have no
    activation: they are the head Conv nodes whose output does not feed a Sigmoid.
    """
    import onnx

    g = onnx.load(str(model_path)).graph
    consumers: dict[str, list[str]] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n.op_type)
    head = [n for n in g.node if n.op_type == "Conv" and "/model.23/" in n.name]
    return [n.name for n in head if "Sigmoid" not in consumers.get(n.output[0], [])]


def quantize_int8(
    fp32_model: str | Path,
    out: str | Path,
    calib_images: list[str | Path],
    keep_head_fp32: bool = True,
    per_channel: bool = True,
    signed_activations: bool = False,
    op_types: list[str] | None = ("Conv", "MatMul"),
) -> Path:
    """Static INT8 quantization in QDQ format. Returns the output path.

    op_types=None quantizes every op type ONNX Runtime supports (Sigmoid, Mul,
    Add, Concat, ... too), which removes float islands between INT8 convs.
    """
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_model, out = Path(fp32_model), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prepped = out.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_model), str(prepped), skip_symbolic_shape=True)

    graph = onnx.load(str(prepped)).graph
    input_name = graph.input[0].name
    exclude = head_output_convs(prepped) if keep_head_fp32 else []
    if not op_types:
        # The head's post-processing (DFL softmax, sigmoid, stride scaling, and the final Concat
        # that joins box coordinates in pixels with class scores in [0, 1]) must stay FP32: one
        # INT8 scale cannot cover both ranges and every class score would round to zero.
        exclude += [n.name for n in graph.node if "/model.23/" in n.name and n.op_type != "Conv"]
    quantize_static(
        str(prepped),
        str(out),
        ImageReader(calib_images, input_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8 if signed_activations else QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.Percentile,
        op_types_to_quantize=list(op_types) if op_types else None,
        nodes_to_exclude=exclude,
        extra_options={"CalibPercentile": 99.99},
    )
    prepped.unlink(missing_ok=True)
    return out
