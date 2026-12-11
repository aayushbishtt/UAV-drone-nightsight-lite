"""Extract a zip archive entry by entry, skipping damaged entries instead of stopping.

The Hugging Face mirror of DroneVehicle's train.zip has a few entries whose
CRC check fails. Python's zipfile reads each entry through the central
directory, so one damaged entry does not affect the ones after it.
"""

from __future__ import annotations

import zipfile
import zlib
from pathlib import Path


def safe_extract(archive: str | Path, dest: str | Path) -> list[str]:
    """Extract every intact entry into dest. Returns the names of damaged entries (not written)."""
    dest = Path(dest).resolve()
    bad: list[str] = []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"unsafe path in archive: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            try:
                data = z.read(info)  # raises on CRC mismatch or bad compressed data
            except (zipfile.BadZipFile, zlib.error, EOFError):
                bad.append(info.filename)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return bad
