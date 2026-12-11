import cv2
import numpy as np
import pytest

from nightsight import CLASSES
from nightsight.dronevehicle import (
    BORDER,
    build,
    class_index,
    crop_border,
    parse_label,
    split_for,
    yolo_obb_lines,
)

# The two XML layouts found in the RGB and IR label folders.
RGB_STYLE = """<?xml version='1.0' encoding='utf-8'?>
<annotation><folder>seq</folder><filename>DJI_0001</filename>
  <size><width>840</width><height>712</height><depth>3</depth></size>
  <object><name>car</name><pose>Unspecified</pose><truncated>0</truncated><difficult>0</difficult>
    <polygon><x1>200</x1><y1>200</y1><x2>240</x2><y2>200</y2><x3>240</x3><y3>220</y3><x4>200</x4><y4>220</y4></polygon>
  </object>
  <object><name>feright car</name>
    <polygon><x1>300</x1><y1>300</y1><x2>400</x2><y2>300</y2><x3>400</x3><y3>340</y3><x4>300</x4><y4>340</y4></polygon>
  </object>
</annotation>"""

IR_STYLE = (
    '<?xml version="1.0" encoding="UTF-8"?><annotation><filename>DJI_0001_R.jpg</filename>'
    "<object><id>feright_car</id><name>feright_car</name><polygon><x1>300</x1><y1>300</y1><x2>400</x2>"
    "<y2>300</y2><x3>400</x3><y3>340</y3><x4>300</x4><y4>340</y4></polygon></object><sub_labels/>"
    "<object><name>truck</name><bndbox><xmin>500</xmin><ymin>400</ymin><xmax>560</xmax><ymax>430</ymax></bndbox></object>"
    "</annotation>"
)


def test_parse_rgb_style_crops_border_and_normalises():
    boxes = parse_label(RGB_STYLE)
    assert [CLASSES[b.cls] for b in boxes] == ["car", "freight_car"]
    # (200, 200) in the 840x712 image is (100, 100) in the 640x512 frame.
    assert boxes[0].poly[0] == pytest.approx([100 / 640, 100 / 512])
    assert boxes[0].poly[2] == pytest.approx([140 / 640, 120 / 512])


def test_parse_ir_style_and_bndbox():
    boxes = parse_label(IR_STYLE)
    assert [CLASSES[b.cls] for b in boxes] == ["freight_car", "truck"]
    assert boxes[1].poly[1] == pytest.approx([460 / 640, 300 / 512])


def test_unknown_class_names_are_skipped_and_reported():
    xml = _xml_with([(200, 200), (240, 200), (240, 220), (200, 220)]).replace("<name>car</name>", "<name>*</name>")
    skipped = []
    assert parse_label(xml, skipped) == []
    assert skipped == ["*"]


def test_class_aliases():
    assert CLASSES[class_index("feright_car")] == "freight_car"
    assert CLASSES[class_index(" Feright car ")] == "freight_car"
    with pytest.raises(KeyError):
        class_index("tank")


def _xml_with(poly):
    pts = "".join(f"<x{i+1}>{x}</x{i+1}><y{i+1}>{y}</y{i+1}>" for i, (x, y) in enumerate(poly))
    return f"<annotation><object><name>car</name><polygon>{pts}</polygon></object></annotation>"


def test_box_mostly_in_border_is_dropped():
    # 40x20 box with only 10 px of its width inside the frame.
    assert parse_label(_xml_with([(70, 300), (110, 300), (110, 320), (70, 320)])) == []


def test_box_partly_clipped_is_kept_and_clipped():
    # 40x20 box with 30 px of its width inside the frame.
    (box,) = parse_label(_xml_with([(90, 300), (130, 300), (130, 320), (90, 320)]))
    assert box.poly[:, 0].min() == 0.0


def test_tiny_box_is_dropped():
    assert parse_label(_xml_with([(300, 300), (302, 300), (302, 302), (300, 302)])) == []


def test_yolo_obb_line_format():
    line = yolo_obb_lines(parse_label(RGB_STYLE)[:1]).strip().split()
    assert line[0] == "0" and len(line) == 9
    assert all(0.0 <= float(v) <= 1.0 for v in line[1:])


def test_crop_border():
    img = np.zeros((712, 840, 3), np.uint8)
    assert crop_border(img).shape == (512, 640, 3)


def test_split_for():
    assert split_for("val", "00042") == "test"
    assert split_for("train", "00042") == "val"  # block 0
    assert split_for("train", "00142") == "train"  # block 1
    assert split_for("train", "01042") == "val"  # block 10


def _fake_raw(root, split, ids):
    rng = np.random.default_rng(0)
    for sub in ("img", "imgr", "label", "labelr"):
        (root / split / f"{split}{sub}").mkdir(parents=True, exist_ok=True)
    for i, image_id in enumerate(ids):
        level = 20 if i % 2 else 150  # one dark, one bright
        img = np.full((712, 840, 3), 255, np.uint8)
        img[BORDER:-BORDER, BORDER:-BORDER] = np.clip(level + rng.normal(0, 5, (512, 640, 3)), 0, 255)
        cv2.imwrite(str(root / split / f"{split}img" / f"{image_id}.jpg"), img)
        cv2.imwrite(str(root / split / f"{split}imgr" / f"{image_id}.jpg"), img)
        (root / split / f"{split}label" / f"{image_id}.xml").write_text(RGB_STYLE)
        (root / split / f"{split}labelr" / f"{image_id}.xml").write_text(IR_STYLE)


def test_build_end_to_end(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _fake_raw(raw, "train", ["00001", "00101", "00102"])
    _fake_raw(raw, "val", ["00001"])
    rows = build(raw, out, seed=0, workers=1, kd_size=1)

    assert {r["split"] for r in rows} == {"train", "val", "test"}
    img = cv2.imread(str(out / "rgb" / "images" / "train" / "00101.jpg"))
    assert img.shape == (256, 320, 3)
    assert (out / "ir" / "labels" / "test" / "00001.txt").read_text().count("\n") == 2
    assert (out / "rgb.yaml").read_text().count("freight_car") == 1
    kd = (out / "kd_subset_rgb.txt").read_text().split()
    assert len(kd) == 1 and kd[0].endswith("00101.jpg")  # the darkest training image (odd index = dark)

    # Same seed -> byte-identical output.
    rows2 = build(raw, tmp_path / "out2", seed=0, workers=1, kd_size=1)
    assert rows == rows2
    a = (out / "rgb" / "images" / "train" / "00101.jpg").read_bytes()
    b = (tmp_path / "out2" / "rgb" / "images" / "train" / "00101.jpg").read_bytes()
    assert a == b
