"""Gradio UI for emoji fusion stickers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr

from src.diffusion import diffuse
from src.qwen_backend import (
    API_URL,
    MODEL_ENDPOINTS_URL,
    MODEL_ID,
    enhance_with_qwen,
    load_env_file,
    load_qwen_model,
)
from src.stylize import stylize
from src.validation import ValidationError, collect_uploads, validate_images

load_env_file()

QWEN_MODEL = {
    "id": MODEL_ID,
    "generation_url": API_URL,
    "endpoints_url": MODEL_ENDPOINTS_URL,
    "provider": "alibaba",
}
_QWEN_MODEL_LOADED = False


def load_qwen_into_app() -> dict:
    """Load the Qwen Image 2.1 Turbo model endpoint into this app."""
    global QWEN_MODEL, _QWEN_MODEL_LOADED
    if _QWEN_MODEL_LOADED:
        return QWEN_MODEL
    try:
        QWEN_MODEL = load_qwen_model()
    except Exception as exc:  # noqa: BLE001 — keep the UI available if discovery fails
        QWEN_MODEL = {
            "id": MODEL_ID,
            "generation_url": API_URL,
            "endpoints_url": MODEL_ENDPOINTS_URL,
            "provider": "alibaba",
            "error": str(exc),
        }
    _QWEN_MODEL_LOADED = True
    return QWEN_MODEL


IMAGE_LABELS = ("Image 1", "Image 2 (optional)", "Image 3 (optional)")


def pillow_sticker(images):
    """Run the local Pillow blend and sticker pipeline."""
    return stylize(diffuse(images))


def process_uploads(image_1, image_2, image_3, use_qwen):
    """Validate uploads, optionally enhance with Qwen, and return a sticker."""
    try:
        uploads = [image_1, image_2, image_3]
        images = validate_images(uploads, labels=IMAGE_LABELS)
        paths = [str(path) for path in collect_uploads(uploads)]
        count = len(images)

        if not use_qwen:
            sticker = pillow_sticker(images)
            return (
                sticker,
                f"Created a sticker from {count} image(s) with the Pillow fast path.",
                "Qwen enhancement is off.",
            )

        try:
            model = load_qwen_into_app()
            sticker = enhance_with_qwen(paths, model=model)
            return (
                sticker,
                f"Created a sticker from {count} image(s) with {model['id']}.",
                f"Qwen enhancement succeeded via {model['generation_url']}.",
            )
        except Exception as exc:  # noqa: BLE001 — fall back and show the reason
            sticker = pillow_sticker(images)
            warning = (
                f"Qwen enhancement failed ({exc}). "
                "Fell back to the Pillow fast path."
            )
            return sticker, f"Created a sticker from {count} image(s).", warning
    except ValidationError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface unexpected failures in the UI
        raise gr.Error(f"Could not create sticker: {exc}") from exc


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Emoji Fusion Sticker") as demo:
        gr.Markdown(
            """
            # Emoji Fusion Sticker
            Upload 1–3 images. The shorter side must be at least 80 px.
            Non-square images are center-cropped to 1:1, and oversized images
            are scaled down automatically. The app blends them into one pastel,
            die-cut sticker PNG with a white border and transparent background.

            Optional **Qwen AI Enhancement** loads
            `qwen/qwen-image-2.1-turbo` from
            `https://openrouter.ai/api/v1/images/models/qwen/qwen-image-2.1-turbo/endpoints`
            and generates with `POST https://openrouter.ai/api/v1/images`
            when `OPENROUTER_API_KEY` is set
            in the environment or in a local `.env` file. Qwen uses details
            from every uploaded image and invents one coherent funny die-cut
            sticker. It does not overlay or diffuse the originals.
            If the key is missing or the call fails, the app falls back to the
            local Pillow path.
            """
        )
        with gr.Row():
            image_1 = gr.Image(
                label="Image 1",
                type="filepath",
                sources=["upload"],
            )
            image_2 = gr.Image(
                label="Image 2 (optional)",
                type="filepath",
                sources=["upload"],
            )
            image_3 = gr.Image(
                label="Image 3 (optional)",
                type="filepath",
                sources=["upload"],
            )
        use_qwen = gr.Checkbox(
            label="Use Qwen AI Enhancement (OpenRouter)",
            value=False,
        )
        diffuse_btn = gr.Button("Diffuse", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)
        ai_status = gr.Textbox(label="AI Status", interactive=False)
        output = gr.Image(label="Sticker output", type="pil", format="png")

        diffuse_btn.click(
            fn=process_uploads,
            inputs=[image_1, image_2, image_3, use_qwen],
            outputs=[output, status, ai_status],
        )

        gr.Markdown(
            """
            Sample files live in `assets/sample_inputs/`. Accepted types:
            `.png`, `.jpg`, `.jpeg`, `.webp`.
            """
        )
    return demo


demo = build_ui()


if __name__ == "__main__":
    load_qwen_into_app()
    demo.launch()
