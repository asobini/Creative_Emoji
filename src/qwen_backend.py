"""Optional Qwen Image 2.1 Turbo enhancement via OpenRouter."""

from __future__ import annotations

import base64
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Optional, Sequence

import requests
from PIL import Image

from src.preprocess import prepare_image

MODEL_ID = "qwen/qwen-image-2.1-turbo"
# Generation endpoint for this image model.
API_URL = "https://openrouter.ai/api/v1/images"
# Model-specific endpoint record published by OpenRouter.
MODEL_ENDPOINTS_URL = (
    "https://openrouter.ai/api/v1/images/models/"
    "qwen/qwen-image-2.1-turbo/endpoints"
)
TIMEOUT_SECONDS = 120
REFERENCE_MAX_SIDE = 1024
MAX_REFERENCES = 3
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_PROMPT = (
    "Study every reference image and use details from all of them. Create one "
    "new coherent image from the context of those inputs. Use imagination and "
    "be creative. The result must contain recognizable elements from each "
    "input image, woven into a single unified scene or character. Do not "
    "overlay, blend, diffuse, stack, or place the original images side by "
    "side. Do not keep the inputs as separate pictures. Invent a funny "
    "die-cut sticker illustration with pastel colors, a thick white outline, "
    "a soft drop shadow, and clean edges. Transparent background with an "
    "alpha channel. Center that one sticker on a 1:1 canvas. No photo "
    "background, no collage grid, no captions, and no extra text."
)


class QwenBackendError(RuntimeError):
    """Raised when the OpenRouter image call cannot be completed."""


def load_env_file(path: Optional[Path] = None) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ.

    Existing environment variables are left unchanged. Missing files are ignored.
    """
    env_path = Path(path) if path is not None else ENV_FILE
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def load_qwen_model(timeout: int = 30) -> dict:
    """Load the Qwen Image 2.1 Turbo endpoint record from OpenRouter.

    Returns the model id, generation URL, and provider slug used for requests.
    """
    try:
        response = requests.get(MODEL_ENDPOINTS_URL, timeout=timeout)
    except requests.RequestException as exc:
        raise QwenBackendError(f"Could not load Qwen model endpoint: {exc}") from exc

    if response.status_code != 200:
        raise QwenBackendError(
            f"Qwen model endpoint returned HTTP {response.status_code}: {response.text}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise QwenBackendError(
            f"Qwen model endpoint returned non-JSON content: {response.text}"
        ) from exc

    endpoints = payload.get("endpoints") or []
    if payload.get("id") != MODEL_ID or not endpoints:
        raise QwenBackendError(f"Qwen model endpoint record is incomplete: {payload}")

    provider = endpoints[0].get("provider_tag") or endpoints[0].get("provider_slug")
    return {
        "id": MODEL_ID,
        "generation_url": API_URL,
        "endpoints_url": MODEL_ENDPOINTS_URL,
        "provider": provider,
        "endpoints": endpoints,
    }


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Return an explicit key, OPENROUTER_API_KEY, or the value from .env."""
    if api_key is None:
        load_env_file()
    key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
    if key is None or not str(key).strip():
        raise QwenBackendError(
            "OPENROUTER_API_KEY is not set. Put it in the environment or in "
            f"{ENV_FILE}, or leave Qwen enhancement unchecked to use the "
            "Pillow fast path."
        )
    return str(key).strip()


def image_path_to_data_url(path: str) -> str:
    """Load an image, crop/downscale it, and return a PNG data URL."""
    with Image.open(path) as img:
        img.load()
        prepared = prepare_image(img.convert("RGBA"), max_side=REFERENCE_MAX_SIDE)
    buffer = BytesIO()
    prepared.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_request_body(
    image_paths: Sequence[str],
    prompt: Optional[str] = None,
    model: Optional[dict] = None,
) -> dict:
    """Build the OpenRouter /api/v1/images JSON body."""
    paths = [str(path) for path in image_paths if path]
    if not paths:
        raise QwenBackendError("Qwen enhancement needs at least one image.")
    if len(paths) > MAX_REFERENCES:
        raise QwenBackendError(f"Qwen enhancement accepts at most {MAX_REFERENCES} images.")

    loaded = model or {}
    provider = loaded.get("provider") or "alibaba"
    return {
        "model": loaded.get("id") or MODEL_ID,
        "prompt": prompt or DEFAULT_PROMPT,
        "input_references": [
            {"type": "image_url", "image_url": {"url": image_path_to_data_url(path)}}
            for path in paths
        ],
        "background": "transparent",
        "output_format": "png",
        "aspect_ratio": "1:1",
        "response_format": "url",
        "provider": {
            "only": [provider],
            "allow_fallbacks": False,
        },
    }


def _decode_b64_image(payload: str) -> Image.Image:
    raw = payload
    if "," in raw and raw.strip().startswith("data:"):
        raw = raw.split(",", 1)[1]
    image = Image.open(BytesIO(base64.b64decode(raw)))
    image.load()
    return image.convert("RGBA")


def _image_from_response(data: dict, timeout: int = TIMEOUT_SECONDS) -> Image.Image:
    items = data.get("data") or []
    if not items:
        raise QwenBackendError(f"OpenRouter returned no image data: {data}")

    first = items[0]
    if first.get("url"):
        download = requests.get(first["url"], timeout=timeout)
        try:
            download.raise_for_status()
        except requests.RequestException as exc:
            raise QwenBackendError(
                f"Failed to download Qwen image ({download.status_code}): {download.text}"
            ) from exc
        image = Image.open(BytesIO(download.content))
        image.load()
        return image.convert("RGBA")

    if first.get("b64_json"):
        return _decode_b64_image(first["b64_json"])

    raise QwenBackendError(f"OpenRouter response had neither url nor b64_json: {first}")


def enhance_with_qwen(
    image_paths: list[str],
    prompt: str = None,
    api_key: str = None,
    model: dict = None,
) -> Image.Image:
    """Call Qwen Image 2.1 Turbo and return a transparent sticker PNG.

    Reads OPENROUTER_API_KEY when ``api_key`` is omitted. Raises
    QwenBackendError when the key is missing or the API call fails.
    """
    key = resolve_api_key(api_key)
    loaded = model or load_qwen_model()
    body = build_request_body(image_paths, prompt=prompt, model=loaded)
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    generation_url = loaded.get("generation_url") or API_URL

    try:
        response = requests.post(
            generation_url,
            headers=headers,
            data=json.dumps(body),
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise QwenBackendError(f"OpenRouter request failed: {exc}") from exc

    if response.status_code != 200:
        raise QwenBackendError(
            f"OpenRouter returned HTTP {response.status_code}: {response.text}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise QwenBackendError(
            f"OpenRouter returned non-JSON content: {response.text}"
        ) from exc

    if isinstance(payload, dict) and payload.get("error"):
        raise QwenBackendError(f"OpenRouter error: {payload['error']}")

    return _image_from_response(payload)
