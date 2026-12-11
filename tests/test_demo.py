import numpy as np

from nightsight.demo import Detection, decode, render


def _raw_output(nc=5, n=100):
    """Fake head output (1, 4+nc+1, n): one confident box, the rest near zero."""
    out = np.zeros((1, 4 + nc + 1, n), np.float32)
    out[0, :4, :] = [[160], [128], [40], [20]]  # x, y, w, h in pixels
    out[0, 4 + 2, 0] = 0.9  # class 2 (bus), anchor 0
    out[0, 4 + 2, 1] = 0.8  # duplicate of the same box -> removed by NMS
    out[0, -1, :] = 0.3  # angle in radians
    return out


def test_decode_keeps_one_box_after_rotated_nms():
    dets = decode(_raw_output(), conf=0.25)
    assert len(dets) == 1
    d = dets[0]
    assert d.cls == 2 and abs(d.score - 0.9) < 1e-5
    assert d.poly.shape == (4, 2)
    assert np.allclose(d.poly.mean(0), [160, 128], atol=1e-3)


def test_render_layout():
    rgb = np.full((256, 320, 3), 10, np.uint8)
    ir = np.full((256, 320, 3), 128, np.uint8)
    det = Detection(0, 0.9, np.array([[10, 10], [50, 10], [50, 30], [10, 30]], np.float32))
    stats = dict(model="m.onnx", precision="INT8", size_mb=3.2, runtime="ORT", threads=4, p50=3.0, p95=4.0,
                 machine="cpu", frame="00001", brightness=12.0)
    canvas = render(rgb, ir, [(0, det.poly)], [det], stats, gain=4.0)
    assert canvas.shape == (1024, 1280, 3)
