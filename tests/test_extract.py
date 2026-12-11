import zipfile

import pytest

from nightsight.extract import safe_extract


def _zip_with_corrupted_middle(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("d/a.txt", "first " * 100)
        z.writestr("d/b.txt", "second " * 100)
        z.writestr("d/c.txt", "third " * 100)
    raw = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("d/b.txt")
    # Flip bytes inside b.txt's compressed data (after its 30-byte local header + name).
    start = info.header_offset + 30 + len(info.filename) + 5
    for i in range(start, start + 10):
        raw[i] ^= 0xFF
    path.write_bytes(bytes(raw))


def test_skips_damaged_entry_and_keeps_the_rest(tmp_path):
    archive = tmp_path / "x.zip"
    _zip_with_corrupted_middle(archive)
    bad = safe_extract(archive, tmp_path / "out")
    assert bad == ["d/b.txt"]
    assert (tmp_path / "out" / "d" / "a.txt").read_text().startswith("first")
    assert (tmp_path / "out" / "d" / "c.txt").read_text().startswith("third")
    assert not (tmp_path / "out" / "d" / "b.txt").exists()


def test_rejects_path_traversal(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(ValueError):
        safe_extract(archive, tmp_path / "out")
