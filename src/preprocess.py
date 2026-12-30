"""Crop uploads to a square and downscale oversized images."""

from __future__ import annotations

from PIL import Image

from src.diffusion import CANVAS_SIZE


def center_crop_square(image: Image.Image) -> Image.Image:
    """Center-crop an image so width and height are equal (1:1)."""
    rgba = image.convert("RGBA")
    width, height = rgba.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return rgba.crop((left, top, left + side, top + side))


def downscale_if_needed(image: Image.Image, max_side: int = CANVAS_SIZE) -> Image.Image:
    """Reduce pixel size when either side is larger than ``max_side``."""
    if max_side < 1:
        raise ValueError("max_side must be a positive integer.")
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    return image.resize(new_size, Image.Resampling.LANCZOS)


def prepare_image(image: Image.Image, max_side: int = CANVAS_SIZE) -> Image.Image:
    """Crop to 1:1, then shrink the result if it is larger than the working size."""
    square = center_crop_square(image)
    return downscale_if_needed(square, max_side=max_side)
