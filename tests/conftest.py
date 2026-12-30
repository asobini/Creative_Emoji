"""Shared pytest fixtures and import path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_rgba_image(
    size: tuple[int, int],
    color: tuple[int, int, int, int] = (220, 40, 80, 255),
    circle: bool = True,
) -> Image.Image:
    """Create a solid or circular RGBA test image."""
    width, height = size
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    if circle:
        yy, xx = np.ogrid[:height, :width]
        cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
        radius = min(width, height) * 0.38
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        arr[mask] = color
    else:
        arr[:, :] = color
    return Image.fromarray(arr, mode="RGBA")


@pytest.fixture
def tmp_png(tmp_path: Path):
    def _write(name: str, size: tuple[int, int], color=(200, 50, 90, 255)) -> Path:
        path = tmp_path / name
        make_rgba_image(size, color=color).save(path)
        return path

    return _write
