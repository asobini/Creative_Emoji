"""Tests for square cropping and oversized-image downscaling."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.diffusion import CANVAS_SIZE, diffuse
from src.preprocess import center_crop_square, downscale_if_needed, prepare_image


def _wide_image() -> Image.Image:
    """600×400 image with a unique center band so the crop can be checked."""
    arr = np.zeros((400, 600, 4), dtype=np.uint8)
    arr[:, :] = (10, 10, 10, 255)
    arr[:, 100:500] = (200, 40, 40, 255)
    arr[150:250, 250:350] = (40, 200, 40, 255)
    return Image.fromarray(arr, mode="RGBA")


def test_center_crop_makes_square():
    cropped = center_crop_square(_wide_image())
    assert cropped.size == (400, 400)
    pixels = np.asarray(cropped)
    # The outer 100 px columns were cropped away, so the red band fills the square.
    assert tuple(pixels[0, 0]) == (200, 40, 40, 255)
    assert tuple(pixels[200, 200]) == (40, 200, 40, 255)


def test_downscale_reduces_oversized_square():
    source = Image.new("RGBA", (1600, 1600), (12, 34, 56, 255))
    reduced = downscale_if_needed(source, max_side=CANVAS_SIZE)
    assert reduced.size == (CANVAS_SIZE, CANVAS_SIZE)


def test_downscale_leaves_small_images_unchanged():
    source = Image.new("RGBA", (400, 400), (1, 2, 3, 255))
    assert downscale_if_needed(source).size == (400, 400)


def test_prepare_image_crops_then_downscales():
    prepared = prepare_image(_wide_image().resize((1800, 1200)))
    assert prepared.size == (CANVAS_SIZE, CANVAS_SIZE)


def test_diffuse_accepts_non_square_and_oversized_inputs():
    wide = _wide_image()
    huge = Image.new("RGBA", (2000, 1400), (0, 80, 200, 255))
    out = diffuse([wide, huge])
    assert out.size == (CANVAS_SIZE, CANVAS_SIZE)
    assert out.mode == "RGBA"
