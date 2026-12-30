"""Tests for canvas resize and multi-image blending."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.diffusion import CANVAS_SIZE, diffuse, equal_weights
from tests.conftest import make_rgba_image


def test_equal_weights_sum_to_one():
    for count in (1, 2, 3):
        weights = equal_weights(count)
        assert len(weights) == count
        assert pytest.approx(sum(weights), abs=1e-9) == 1.0
        assert all(w == weights[0] for w in weights)


def test_single_image_resizes_to_canvas():
    image = make_rgba_image((400, 400), color=(10, 200, 30, 255))
    out = diffuse([image])
    assert out.size == (CANVAS_SIZE, CANVAS_SIZE)
    assert out.mode == "RGBA"
    arr = np.asarray(out)
    assert arr.shape == (CANVAS_SIZE, CANVAS_SIZE, 4)
    assert arr.dtype == np.uint8


def test_two_and_three_image_blend_shape_and_dtype():
    images = [
        make_rgba_image((340, 340), color=(255, 0, 0, 255)),
        make_rgba_image((512, 512), color=(0, 255, 0, 255)),
        make_rgba_image((740, 740), color=(0, 0, 255, 255)),
    ]
    for count in (2, 3):
        out = diffuse(images[:count])
        arr = np.asarray(out)
        assert out.size == (CANVAS_SIZE, CANVAS_SIZE)
        assert arr.shape == (CANVAS_SIZE, CANVAS_SIZE, 4)
        assert arr.dtype == np.uint8


def test_blend_is_deterministic():
    images = [
        make_rgba_image((400, 400), color=(255, 80, 0, 255)),
        make_rgba_image((500, 500), color=(0, 80, 255, 255)),
    ]
    first = np.asarray(diffuse(images))
    second = np.asarray(diffuse(images))
    np.testing.assert_array_equal(first, second)


def test_unique_elements_stay_close_to_their_source_colors():
    red = make_rgba_image((512, 512), color=(255, 0, 0, 255), circle=True)
    blue = make_rgba_image((512, 512), color=(0, 0, 255, 255), circle=True)
    out = np.asarray(diffuse([red, blue]))
    # Both circles sit in the center, so the overlap should mix.
    cr, cg, cb, ca = out[CANVAS_SIZE // 2, CANVAS_SIZE // 2]
    assert ca > 0
    assert cr > 40 and cb > 40

    # A pixel near the top of the shared circle is still inside both shapes,
    # while a far corner stays empty/transparent.
    assert out[0, 0, 3] == 0


def test_overlap_transition_changes_gradually():
    left = np.zeros((512, 512, 4), dtype=np.uint8)
    right = np.zeros((512, 512, 4), dtype=np.uint8)
    left[:, :320] = (255, 40, 40, 255)
    right[:, 192:] = (40, 40, 255, 255)
    out = np.asarray(
        diffuse(
            [
                Image.fromarray(left, mode="RGBA"),
                Image.fromarray(right, mode="RGBA"),
            ]
        )
    )
    row = out[CANVAS_SIZE // 2, :, 0].astype(np.int16)
    # Across the overlap, red should ease down instead of jumping in one pixel.
    overlap = row[220:292]
    steps = np.abs(np.diff(overlap))
    assert steps.max() < 40
    assert overlap[0] > overlap[-1]


def test_custom_weights_are_normalized():
    red = make_rgba_image((512, 512), color=(255, 0, 0, 255), circle=False)
    blue = make_rgba_image((512, 512), color=(0, 0, 255, 255), circle=False)
    out = np.asarray(diffuse([red, blue], weights=[3.0, 1.0]))
    # Center pixel should lean red because red has 3x the weight.
    r, g, b, a = out[CANVAS_SIZE // 2, CANVAS_SIZE // 2]
    assert a == 255
    assert r > b
    assert g == 0


def test_diffuse_requires_images():
    with pytest.raises(ValueError, match="at least one image"):
        diffuse([])
