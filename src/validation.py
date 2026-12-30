"""Validate uploaded emoji images for type, count, and pixel dimensions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

from PIL import Image, UnidentifiedImageError

MIN_SIZE = 80
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
MAX_IMAGES = 3

PathLike = Union[str, Path]


class ValidationError(ValueError):
    """Raised when an upload fails type, count, or size checks."""


def _as_path(value: object) -> Optional[Path]:
    """Normalize Gradio filepath / File / None values to a Path."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if isinstance(value, dict):
        value = value.get("path") or value.get("name")
        if value is None:
            return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return Path(stripped)
    # Gradio FileData-like objects
    name = getattr(value, "path", None) or getattr(value, "name", None)
    if name:
        return Path(str(name))
    raise ValidationError(f"Unsupported upload value: {type(value).__name__}.")


def collect_uploads(uploads: Sequence[object]) -> list[Path]:
    """Return provided upload paths, skipping empty optional slots."""
    paths: list[Path] = []
    for item in uploads:
        path = _as_path(item)
        if path is not None:
            paths.append(path)
    return paths


def _check_extension(path: Path, label: str) -> None:
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValidationError(
            f"{label}: unsupported file type '{suffix or '(none)'}'. "
            f"Allowed types: {allowed}."
        )


def validate_image_file(path: PathLike, label: str = "Image") -> Image.Image:
    """Open and validate a single image file.

    Returns an RGBA Pillow image. Raises ValidationError with a clear message
    when the file is missing, the wrong type, unreadable, or the shorter side
    is below 80 px. There is no maximum size; oversized images are cropped
    and downscaled later in preprocessing.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ValidationError(f"{label}: file not found ({file_path}).")

    _check_extension(file_path, label)

    try:
        with Image.open(file_path) as img:
            img.load()
            image_format = (img.format or "").upper()
            width, height = img.size
            converted = img.convert("RGBA")
    except UnidentifiedImageError as exc:
        raise ValidationError(f"{label}: could not read image file.") from exc
    except OSError as exc:
        raise ValidationError(f"{label}: could not read image file ({exc}).") from exc

    if image_format and image_format not in ALLOWED_FORMATS:
        raise ValidationError(
            f"{label}: unsupported image format '{image_format}'. "
            "Allowed formats: PNG, JPEG, WEBP."
        )

    shorter = min(width, height)
    if shorter < MIN_SIZE:
        raise ValidationError(
            f"{label}: image is {width}×{height} px. The shorter side is "
            f"{shorter} px, which is smaller than the minimum {MIN_SIZE} px "
            "needed for a square crop."
        )

    return converted


def validate_images(
    uploads: Iterable[object],
    labels: Optional[Sequence[str]] = None,
) -> list[Image.Image]:
    """Validate 1–3 uploads and return RGBA images in upload order.

    Empty optional slots are ignored. Zero images is an error.
    """
    upload_list = list(uploads)
    if labels is None:
        labels = [f"Image {i + 1}" for i in range(len(upload_list))]
    if len(labels) != len(upload_list):
        raise ValidationError("Internal error: labels must match upload slots.")

    selected: list[tuple[str, Path]] = []
    for label, item in zip(labels, upload_list):
        path = _as_path(item)
        if path is not None:
            selected.append((label, path))

    if not selected:
        raise ValidationError(
            "Please upload at least one image. Image 1 is required; "
            "Images 2 and 3 are optional."
        )
    if len(selected) > MAX_IMAGES:
        raise ValidationError(f"Please upload at most {MAX_IMAGES} images.")

    return [validate_image_file(path, label=label) for label, path in selected]
