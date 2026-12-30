"""Tests for pastel grading and die-cut sticker compositing."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.stylize import apply_die_cut, apply_pastel, extract_foreground_mask, stylize
from tests.conftest import make_rgba_image


def _mean_saturation_and_value(image: Image.Image) -> tuple[float, float]:
    arr = np.asarray(image.convert("RGBA"), dtype=np.float32)
    rgb = arr[..., :3] / 255.0
    alpha = arr[..., 3] > 16
    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    sat = np.where(maxc <= 1e-8, 0.0, (maxc - minc) / np.maximum(maxc, 1e-8))
    return float(sat[alpha].mean()), float(maxc[alpha].mean())


def test_pastel_reduces_saturation_and_lifts_lightness():
    source = make_rgba_image((256, 256), color=(220, 20, 40, 255))
    pastel = apply_pastel(source)
    src_sat, src_val = _mean_saturation_and_value(source)
    out_sat, out_val = _mean_saturation_and_value(pastel)
    assert pastel.mode == "RGBA"
    assert pastel.size == source.size
    assert out_sat < src_sat
    assert out_val > src_val


def test_pastel_preserves_transparency():
    source = make_rgba_image((128, 128), color=(30, 180, 90, 255), circle=True)
    pastel = apply_pastel(source)
    src_alpha = np.asarray(source)[..., 3]
    out_alpha = np.asarray(pastel)[..., 3]
    np.testing.assert_array_equal(src_alpha, out_alpha)
    assert out_alpha[0, 0] == 0


def test_die_cut_adds_white_border_and_transparent_corners():
    source = make_rgba_image((128, 128), color=(80, 40, 200, 255), circle=True)
    sticker = apply_die_cut(source, border_px=12, shadow=False)
    arr = np.asarray(sticker)
    assert sticker.mode == "RGBA"
    assert sticker.size[0] > source.size[0]
    assert sticker.size[1] > source.size[1]
    # Corners sit outside the sticker silhouette.
    assert arr[0, 0, 3] == 0
    assert arr[0, -1, 3] == 0
    assert arr[-1, 0, 3] == 0
    assert arr[-1, -1, 3] == 0

    white = (arr[..., 0] == 255) & (arr[..., 1] == 255) & (arr[..., 2] == 255) & (arr[..., 3] == 255)
    assert np.any(white), "expected a white die-cut border"


def test_die_cut_border_surrounds_foreground():
    source = make_rgba_image((160, 160), color=(10, 10, 10, 255), circle=True)
    mask = extract_foreground_mask(source)
    sticker = apply_die_cut(source, border_px=10, shadow=False)
    arr = np.asarray(sticker)
    pad = (sticker.size[0] - source.size[0]) // 2
    # A pixel just outside the original circle should become opaque white border.
    ys, xs = np.where(mask == 0)
    # Find a background pixel near the circle edge.
    cy, cx = 80, 80
    found_border = False
    for y, x in zip(ys, xs):
        if (y - cy) ** 2 + (x - cx) ** 2 <= 70 ** 2:
            pixel = arr[y + pad, x + pad]
            if pixel[3] == 255 and tuple(pixel[:3]) == (255, 255, 255):
                found_border = True
                break
    assert found_border


def test_stylize_pipeline_is_deterministic():
    source = make_rgba_image((200, 200), color=(255, 120, 0, 255))
    first = np.asarray(stylize(source))
    second = np.asarray(stylize(source))
    np.testing.assert_array_equal(first, second)
    assert first[0, 0, 3] == 0
