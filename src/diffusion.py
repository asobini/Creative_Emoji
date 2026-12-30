"""Deterministic multi-image blend onto a shared square canvas."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PIL import Image

CANVAS_SIZE = 512
_EPS = 1e-6


def equal_weights(count: int) -> list[float]:
    """Return equal blend weights that sum to 1."""
    if count < 1:
        raise ValueError("Need at least one image to compute weights.")
    weight = 1.0 / count
    return [weight] * count


def _normalize_weights(count: int, weights: Optional[Sequence[float]]) -> np.ndarray:
    if weights is None:
        values = np.asarray(equal_weights(count), dtype=np.float64)
    else:
        values = np.asarray(list(weights), dtype=np.float64)
        if values.shape != (count,):
            raise ValueError(
                f"Expected {count} blend weights, got {values.size}."
            )
        if np.any(values < 0):
            raise ValueError("Blend weights must be non-negative.")
        total = float(values.sum())
        if total <= 0:
            raise ValueError("Blend weights must sum to a positive value.")
        values = values / total
    return values


def _to_canvas(image: Image.Image, size: int) -> np.ndarray:
    """Crop to 1:1, downscale if needed, then fit the working canvas."""
    from src.preprocess import prepare_image

    rgba = prepare_image(image, max_side=size)
    if rgba.size != (size, size):
        rgba = rgba.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(rgba, dtype=np.float32)


def diffuse(
    images: Sequence[Image.Image],
    weights: Optional[Sequence[float]] = None,
    size: int = CANVAS_SIZE,
) -> Image.Image:
    """Blend 1–3 images into a single RGBA canvas.

    A single image is only resized. Two or three images are combined with
    alpha-aware weighted averaging. Weights default to equal shares that
    sum to 1 and are renormalized if a custom list is provided.
    """
    if not images:
        raise ValueError("diffuse() requires at least one image.")
    if size < 1:
        raise ValueError("Canvas size must be a positive integer.")

    weight_arr = _normalize_weights(len(images), weights)
    canvases = [_to_canvas(image, size) for image in images]

    if len(canvases) == 1:
        blended = canvases[0]
    else:
        rgb_acc = np.zeros((size, size, 3), dtype=np.float64)
        alpha_acc = np.zeros((size, size, 1), dtype=np.float64)
        for canvas, weight in zip(canvases, weight_arr):
            rgb = canvas[..., :3].astype(np.float64)
            alpha = canvas[..., 3:4].astype(np.float64) / 255.0
            # Premultiplied contribution so transparent pixels do not muddy color.
            rgb_acc += rgb * alpha * float(weight)
            alpha_acc += alpha * float(weight)

        out_alpha = np.clip(alpha_acc, 0.0, 1.0)
        out_rgb = np.divide(
            rgb_acc,
            np.maximum(out_alpha, _EPS),
            out=np.zeros_like(rgb_acc),
            where=out_alpha > _EPS,
        )
        blended = np.concatenate(
            [out_rgb, out_alpha * 255.0],
            axis=-1,
        )

    pixels = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGBA")
