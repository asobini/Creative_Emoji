"""Tests for image size, type, and count validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.validation import MIN_SIZE, ValidationError, validate_image_file, validate_images
from tests.conftest import make_rgba_image


def test_accepts_minimum_size(tmp_png):
    path = tmp_png("min.png", (MIN_SIZE, MIN_SIZE))
    image = validate_image_file(path, label="Image 1")
    assert image.size == (MIN_SIZE, MIN_SIZE)
    assert image.mode == "RGBA"


def test_accepts_non_square_when_shorter_side_meets_minimum(tmp_png):
    path = tmp_png("wide.png", (900, 400))
    image = validate_image_file(path, label="Image 1")
    assert image.size == (900, 400)


def test_accepts_oversized_image(tmp_png):
    path = tmp_png("huge.png", (1600, 1200))
    image = validate_image_file(path, label="Image 1")
    assert image.size == (1600, 1200)


def test_rejects_too_small(tmp_png):
    path = tmp_png("small.png", (800, MIN_SIZE - 1))
    with pytest.raises(ValidationError, match="shorter side"):
        validate_image_file(path, label="Image 1")


def test_rejects_unsupported_extension(tmp_path: Path):
    path = tmp_path / "emoji.gif"
    make_rgba_image((400, 400)).save(path)
    with pytest.raises(ValidationError, match="unsupported file type"):
        validate_image_file(path, label="Image 1")


def test_rejects_missing_file(tmp_path: Path):
    with pytest.raises(ValidationError, match="file not found"):
        validate_image_file(tmp_path / "missing.png", label="Image 1")


def test_requires_at_least_one_image():
    with pytest.raises(ValidationError, match="at least one image"):
        validate_images([None, None, None])


def test_accepts_one_two_or_three_images(tmp_png):
    paths = [
        tmp_png("a.png", (400, 400), color=(255, 0, 0, 255)),
        tmp_png("b.png", (512, 512), color=(0, 255, 0, 255)),
        tmp_png("c.png", (640, 640), color=(0, 0, 255, 255)),
    ]
    assert len(validate_images([paths[0], None, None])) == 1
    assert len(validate_images([paths[0], paths[1], None])) == 2
    assert len(validate_images(paths)) == 3


def test_jpeg_and_webp_are_allowed(tmp_path: Path):
    rgb = make_rgba_image((400, 400), circle=False).convert("RGB")
    jpeg_path = tmp_path / "emoji.jpg"
    webp_path = tmp_path / "emoji.webp"
    rgb.save(jpeg_path, quality=90)
    rgb.save(webp_path)
    assert validate_image_file(jpeg_path).size == (400, 400)
    assert validate_image_file(webp_path).size == (400, 400)


def test_validate_images_reports_slot_label(tmp_png):
    good = tmp_png("good.png", (400, 400))
    bad = tmp_png("bad.png", (40, 40))
    with pytest.raises(ValidationError, match="Image 2"):
        validate_images([good, bad, None], labels=["Image 1", "Image 2 (optional)", "Image 3 (optional)"])
