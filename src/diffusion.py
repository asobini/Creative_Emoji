"""Deterministic multi-image blend onto a shared square canvas."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageFilter

CANVAS_SIZE = 512
_EPS = 1e-6
_MASK_FEATHER_PX = 22
_CONTENT_DISTANCE = 28.0
_OVERLAP_BLUR_PX = 3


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


def _corner_background_color(rgb: np.ndarray) -> np.ndarray:
    """Estimate background color from the four corner patches."""
    height, width = rgb.shape[:2]
    patch = max(2, min(8, height // 16, width // 16))
    samples = np.concatenate(
        [
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, -patch:].reshape(-1, 3),
            rgb[-patch:, :patch].reshape(-1, 3),
            rgb[-patch:, -patch:].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples, axis=0)


def _feather_mask(mask: np.ndarray, radius: int = _MASK_FEATHER_PX) -> np.ndarray:
    """Blur a 0–1 mask so element edges fade instead of cutting hard."""
    clipped = np.clip(mask, 0.0, 1.0)
    image = Image.fromarray(np.rint(clipped * 255.0).astype(np.uint8), mode="L")
    if radius > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(image, dtype=np.float64) / 255.0


def _content_mask(canvas: np.ndarray) -> np.ndarray:
    """Return a soft 0–1 mask of the visible element in one canvas.

    Transparent pixels stay empty. Opaque artwork is separated from the
    corner background color, then the mask is feathered.
    """
    alpha = canvas[..., 3] / 255.0
    if float(np.mean(alpha < 0.98)) > 0.02:
        return _feather_mask(alpha)

    rgb = canvas[..., :3]
    background = _corner_background_color(rgb)
    distance = np.linalg.norm(rgb - background.reshape(1, 1, 3), axis=-1)
    hard = np.clip((distance - 8.0) / _CONTENT_DISTANCE, 0.0, 1.0)
    if float(np.mean(hard > 0.15)) < 0.02:
        return np.ones(alpha.shape, dtype=np.float64)
    return _feather_mask(hard)


def _soften_overlaps(rgb: np.ndarray, masks: Sequence[np.ndarray]) -> np.ndarray:
    """Blur only the regions where two or more elements overlap."""
    coverage = np.zeros(masks[0].shape, dtype=np.float64)
    for mask in masks:
        coverage += (mask > 0.18).astype(np.float64)
    overlap = _feather_mask((coverage >= 2.0).astype(np.float64), radius=8)
    if float(overlap.max()) <= 0:
        return rgb

    image = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), mode="RGB")
    blurred = np.asarray(
        image.filter(ImageFilter.GaussianBlur(radius=_OVERLAP_BLUR_PX)),
        dtype=np.float64,
    )
    mix = overlap[..., None]
    return rgb * (1.0 - mix) + blurred * mix


def _blend_with_pixel_weights(
    canvases: Sequence[np.ndarray],
    pixel_weights: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-aware blend using a weight map for every input image."""
    size = canvases[0].shape[0]
    rgb_acc = np.zeros((size, size, 3), dtype=np.float64)
    alpha_acc = np.zeros((size, size), dtype=np.float64)
    weight_acc = np.zeros((size, size), dtype=np.float64)

    for canvas, weight in zip(canvases, pixel_weights):
        rgb = canvas[..., :3].astype(np.float64)
        alpha = canvas[..., 3].astype(np.float64) / 255.0
        contrib = weight * np.maximum(alpha, 0.0)
        rgb_acc += rgb * contrib[..., None]
        alpha_acc += alpha * weight
        weight_acc += contrib

    out_rgb = np.divide(
        rgb_acc,
        np.maximum(weight_acc, _EPS)[..., None],
        out=np.zeros_like(rgb_acc),
        where=weight_acc[..., None] > _EPS,
    )
    out_alpha = np.clip(alpha_acc, 0.0, 1.0)
    return out_rgb, out_alpha


def diffuse(
    images: Sequence[Image.Image],
    weights: Optional[Sequence[float]] = None,
    size: int = CANVAS_SIZE,
) -> Image.Image:
    """Blend 1–3 images into a single RGBA canvas.

    A single image is only resized. Two or three images keep each visible
    element where it is unique, then feather and blend the overlapping
    regions so the joins look continuous. Weights default to equal shares
    that sum to 1 and are renormalized if a custom list is provided.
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
        masks = [_content_mask(canvas) for canvas in canvases]
        content_weights = [
            mask * float(weight) for mask, weight in zip(masks, weight_arr)
        ]
        background_weights = [
            np.full((size, size), float(weight), dtype=np.float64)
            for weight in weight_arr
        ]
        fg_rgb, fg_alpha = _blend_with_pixel_weights(canvases, content_weights)
        bg_rgb, bg_alpha = _blend_with_pixel_weights(canvases, background_weights)

        content_strength = np.clip(sum(content_weights), 0.0, 1.0)
        # Soften the handoff from shared background into the fused elements.
        content_strength = _feather_mask(content_strength, radius=10)
        fg_rgb = _soften_overlaps(fg_rgb, masks)
        out_rgb = (
            fg_rgb * content_strength[..., None]
            + bg_rgb * (1.0 - content_strength[..., None])
        )
        out_alpha = (
            fg_alpha * content_strength + bg_alpha * (1.0 - content_strength)
        )
        blended = np.concatenate(
            [out_rgb, np.clip(out_alpha, 0.0, 1.0)[..., None] * 255.0],
            axis=-1,
        )

    pixels = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGBA")
