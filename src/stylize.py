"""Pastel color grade and die-cut sticker compositing."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_BORDER_PX = 12
DEFAULT_SHADOW_OFFSET = (4, 6)
DEFAULT_SHADOW_BLUR = 6
DEFAULT_SHADOW_OPACITY = 90
_ALPHA_FOREGROUND = 16
_CORNER_BG_DISTANCE = 28.0


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized RGB→HSV. rgb is float in [0, 1], shape (..., 3)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    delta = maxc - minc

    hue = np.zeros_like(maxc)
    safe_delta = np.maximum(delta, 1e-8)
    rc = (maxc - r) / safe_delta
    gc = (maxc - g) / safe_delta
    bc = (maxc - b) / safe_delta

    hue = np.where((maxc == r) & (delta > 0), bc - gc, hue)
    hue = np.where((maxc == g) & (delta > 0), 2.0 + rc - bc, hue)
    hue = np.where((maxc == b) & (delta > 0), 4.0 + gc - rc, hue)
    hue = (hue / 6.0) % 1.0

    sat = np.where(maxc <= 1e-8, 0.0, delta / np.maximum(maxc, 1e-8))
    return np.stack([hue, sat, maxc], axis=-1)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Vectorized HSV→RGB. hsv is float, H in [0, 1], S/V in [0, 1]."""
    h = hsv[..., 0] * 6.0
    s = hsv[..., 1]
    v = hsv[..., 2]
    i = np.floor(h).astype(np.int32)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i_mod = i % 6

    r = np.choose(i_mod, [v, q, p, p, t, v])
    g = np.choose(i_mod, [t, v, v, q, p, p])
    b = np.choose(i_mod, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def apply_pastel(
    img: Image.Image,
    saturation_scale: float = 0.48,
    lightness_lift: float = 0.38,
    white_mix: float = 0.16,
    tint_mix: float = 0.12,
    tint_rgb: tuple[float, float, float] = (0.97, 0.91, 0.95),
) -> Image.Image:
    """Shift colors toward a light pastel palette while preserving alpha.

    Saturation is reduced in HSV, value is lifted, then RGB is mixed toward
    white and a pale pink tint. The transform is deterministic.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    rgb = arr[..., :3] / 255.0
    alpha = arr[..., 3]

    hsv = _rgb_to_hsv(rgb)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation_scale, 0.0, 1.0)
    hsv[..., 2] = np.clip(hsv[..., 2] + (1.0 - hsv[..., 2]) * lightness_lift, 0.0, 1.0)
    pastel = _hsv_to_rgb(hsv)

    tint = np.asarray(tint_rgb, dtype=np.float32).reshape(1, 1, 3)
    pastel = pastel * (1.0 - tint_mix) + tint * tint_mix
    pastel = pastel * (1.0 - white_mix) + white_mix
    pastel = np.clip(pastel, 0.0, 1.0)

    out = np.empty_like(arr, dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(pastel * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.rint(alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def _corner_background_color(rgb: np.ndarray) -> np.ndarray:
    """Estimate background color from the four corner patches."""
    h, w = rgb.shape[:2]
    patch = max(2, min(8, h // 16, w // 16))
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


def extract_foreground_mask(img: Image.Image) -> np.ndarray:
    """Return a uint8 foreground mask (0 or 255).

    Uses the alpha channel when the image has meaningful transparency.
    Otherwise treats pixels close to the corner background color as empty,
    falling back to a luminance threshold.
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
    alpha = rgba[..., 3]
    if float(np.mean(alpha < 250)) > 0.02:
        return np.where(alpha >= _ALPHA_FOREGROUND, 255, 0).astype(np.uint8)

    rgb = rgba[..., :3]
    bg = _corner_background_color(rgb)
    distance = np.linalg.norm(rgb - bg.reshape(1, 1, 3), axis=-1)
    mask = distance >= _CORNER_BG_DISTANCE

    # If almost everything looks like background, fall back to luminance.
    if float(np.mean(mask)) < 0.02 or float(np.mean(mask)) > 0.98:
        luminance = (
            0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        )
        # Keep mid/dark content; drop near-white fills common in emoji art.
        mask = luminance < 245.0

    if not np.any(mask):
        mask = np.ones(alpha.shape, dtype=bool)

    return np.where(mask, 255, 0).astype(np.uint8)


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a binary mask with a disk kernel of the given radius."""
    if radius <= 0:
        return mask.copy()
    binary = mask > 0
    height, width = binary.shape
    padded = np.pad(binary, radius, mode="constant", constant_values=False)
    dilated = np.zeros_like(binary)
    radius_sq = radius * radius
    for dy in range(-radius, radius + 1):
        max_dx = int(np.floor(np.sqrt(radius_sq - dy * dy)))
        for dx in range(-max_dx, max_dx + 1):
            dilated |= padded[
                radius + dy : radius + dy + height,
                radius + dx : radius + dx + width,
            ]
    return np.where(dilated, 255, 0).astype(np.uint8)


def _paste_rgba(canvas: Image.Image, layer: Image.Image, xy: tuple[int, int] = (0, 0)) -> None:
    canvas.alpha_composite(layer, dest=xy)


def apply_die_cut(
    img: Image.Image,
    border_px: int = DEFAULT_BORDER_PX,
    shadow: bool = True,
    shadow_offset: tuple[int, int] = DEFAULT_SHADOW_OFFSET,
    shadow_blur: int = DEFAULT_SHADOW_BLUR,
    shadow_opacity: int = DEFAULT_SHADOW_OPACITY,
) -> Image.Image:
    """Turn an image into a die-cut sticker with a white border.

    The foreground is extracted, expanded by ``border_px`` for a thick white
    outline, and optionally given a soft drop shadow. Pixels outside the
    sticker (and shadow) are fully transparent.
    """
    if border_px < 0:
        raise ValueError("border_px must be non-negative.")

    rgba = img.convert("RGBA")
    mask = extract_foreground_mask(rgba)
    dilated = _dilate_mask(mask, border_px)

    pad = border_px + (shadow_blur + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + 2 if shadow else 2)
    width, height = rgba.size
    canvas_w = width + pad * 2
    canvas_h = height + pad * 2

    def _place(array: np.ndarray) -> np.ndarray:
        placed = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        placed[pad : pad + height, pad : pad + width] = array
        return placed

    fg_mask = _place(mask)
    border_mask = _place(dilated)

    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    if shadow:
        shadow_arr = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        ox, oy = shadow_offset
        dst_y0 = pad + oy
        dst_x0 = pad + ox
        # Clip the shifted silhouette to the canvas.
        y0 = max(dst_y0, 0)
        x0 = max(dst_x0, 0)
        y1 = min(dst_y0 + height, canvas_h)
        x1 = min(dst_x0 + width, canvas_w)
        sy0 = y0 - dst_y0
        sx0 = x0 - dst_x0
        sy1 = sy0 + (y1 - y0)
        sx1 = sx0 + (x1 - x0)
        if y1 > y0 and x1 > x0:
            shadow_arr[y0:y1, x0:x1, 3] = (
                dilated[sy0:sy1, sx0:sx1].astype(np.uint16) * shadow_opacity // 255
            ).astype(np.uint8)
        shadow_img = Image.fromarray(shadow_arr, mode="RGBA")
        if shadow_blur > 0:
            shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(radius=shadow_blur))
        _paste_rgba(canvas, shadow_img)

    white = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    white[..., 0:3] = 255
    white[..., 3] = border_mask
    _paste_rgba(canvas, Image.fromarray(white, mode="RGBA"))

    foreground = np.asarray(rgba, dtype=np.uint8).copy()
    # Keep original colors only inside the extracted foreground.
    foreground[..., 3] = np.minimum(foreground[..., 3], mask)
    fg_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    fg_layer.paste(Image.fromarray(foreground, mode="RGBA"), (pad, pad))
    _paste_rgba(canvas, fg_layer)

    return canvas


def stylize(img: Image.Image, border_px: int = DEFAULT_BORDER_PX) -> Image.Image:
    """Apply pastel grading, then the die-cut sticker treatment."""
    return apply_die_cut(apply_pastel(img), border_px=border_px)
