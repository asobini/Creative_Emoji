---
title: Emoji Fusion Sticker
emoji: 😀
colorFrom: yellow
colorTo: pink
sdk: gradio
app_file: app.py
python_version: "3.12"
short_description: Merge up to three emoji images into one sticker.
---

# Emoji Fusion Sticker

A small local web app that accepts up to three emoji images and turns them into a single pastel, die-cut sticker PNG.

Upload one image to restyle it, or upload two or three images to blend them first. The result is a sticker with a thick white border, optional drop shadow, and a transparent background.

## Features

- Gradio UI with three upload slots (`Image 1`, `Image 2 (optional)`, `Image 3 (optional)`)
- Accepts `.png`, `.jpg`, `.jpeg`, and `.webp`
- Accepts non-square images; the shorter side must be at least **80** px
- Optional Qwen Image 2.1 Turbo enhancement through OpenRouter
- Center-crops each upload to a **1:1** square
- No maximum upload size: images larger than the 512 px working size are scaled down by the app
- Works with 1, 2, or 3 images
- Deterministic alpha-aware blend on a 512×512 canvas
- Pastel color grade (lower saturation, higher lightness, light tint)
- Die-cut sticker treatment: foreground mask, white border, soft shadow
- Output PNG with transparency outside the sticker
- Clear validation errors in the UI
- Pytest coverage for validation, diffusion, and stylize

## Installation

```bash
cd emoji-fusion-sticker
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Gradio prints a local URL (usually `http://127.0.0.1:7860`). Open it in a browser.

To enable Qwen enhancement, put your OpenRouter key in a local `.env` file:

```bash
cp .env.example .env
```

Then edit `.env`:

```text
OPENROUTER_API_KEY=your-key-here
```

`python app.py` loads `.env` automatically through `load_env_file()` in `src/qwen_backend.py`. You can also export the variable instead:

```bash
export OPENROUTER_API_KEY="your-key-here"
python app.py
```

An already exported `OPENROUTER_API_KEY` takes priority over `.env`. Do not commit `.env`.

## Usage example

1. Start the app with `python app.py`.
2. Upload `assets/sample_inputs/emoji_sun.png` as **Image 1**.
3. Optionally upload `emoji_heart.png` and `emoji_star.png` as Images 2 and 3.
4. Click **Diffuse**.
5. Download the pastel die-cut sticker from the output panel.

Images whose shorter side is below 80 px are rejected with a message such as:

```text
Image 1: image is 800×40 px. The shorter side is 40 px, which is smaller than the minimum 80 px needed for a square crop.
```

A 1600×900 upload is accepted, cropped to 900×900, then scaled down to the working size.

The same pipeline can be called from Python:

```python
from PIL import Image
from src.diffusion import diffuse
from src.stylize import stylize
from src.validation import validate_images

images = validate_images(["assets/sample_inputs/emoji_sun.png"])
sticker = stylize(diffuse(images))
sticker.save("outputs/sticker.png")
```

## Project structure

```text
emoji-fusion-sticker/
├── app.py                  # Gradio UI entrypoint
├── src/
│   ├── __init__.py
│   ├── validation.py       # image size/type validation
│   ├── preprocess.py       # square crop and downscale
│   ├── diffusion.py        # multi-image blend logic
│   ├── stylize.py          # pastel + die-cut sticker transform
│   └── qwen_backend.py     # optional OpenRouter Qwen enhancement
├── tests/
│   ├── test_validation.py
│   ├── test_preprocess.py
│   ├── test_diffusion.py
│   ├── test_stylize.py
│   └── test_qwen_backend.py
├── assets/
│   └── sample_inputs/      # sample emoji PNGs
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Architecture

1. **Validate** (`src/validation.py`) — check file type, count (1–3), and that the shorter side is at least 80 px.
2. **Preprocess** (`src/preprocess.py`) — center-crop to 1:1 and downscale if the square is larger than 512 px.
3. **Diffuse** (`src/diffusion.py`) — fit every input to 512×512 and fuse the visible elements. Unique parts stay close to their source image, and overlapping regions are feathered so the joins blend smoothly. A single image is only prepared and resized.
4. **Stylize** (`src/stylize.py`) — `apply_pastel()` grades colors, then `apply_die_cut()` extracts a foreground mask, draws a white border, and composites a soft shadow.

Blend weights are configurable through `diffuse(images, weights=[...])`. The default is equal weights.

If **Use Qwen AI Enhancement (OpenRouter)** is checked, `src/qwen_backend.py` sends the prepared images to `POST https://openrouter.ai/api/v1/images`. The prompt asks Qwen to use details from every input and invent one coherent funny die-cut sticker, without overlaying or diffusing the originals. On success that result is shown. On failure the Pillow path above is used instead.

## AI Enhancement (Optional)

Qwen Image 2.1 Turbo is called through OpenRouter when the checkbox is enabled.

- Model: `qwen/qwen-image-2.1-turbo`
- Model endpoint record: `GET https://openrouter.ai/api/v1/images/models/qwen/qwen-image-2.1-turbo/endpoints`
- Generation endpoint: `POST https://openrouter.ai/api/v1/images`
- `app.py` loads the Qwen model endpoint at startup and pins requests to the `alibaba` provider
- Requires the `OPENROUTER_API_KEY` environment variable
- Cost: from about **$0.0184 per image**
- Latency: typically about **15–30 seconds**
- The request sends up to 3 reference images, `background: "transparent"`, `output_format: "png"`, `aspect_ratio: "1:1"`, `response_format: "url"`, and pins `provider.only` to `alibaba`
- The prompt tells Qwen to use details from all input images and create one coherent funny sticker, with no overlays or blended copies of the originals

## Fallback Behavior

If the checkbox is off, the app always uses the built-in Pillow fast path.

If the checkbox is on and the API key is missing, the network call fails, or the request times out, the app automatically falls back to the Pillow path and writes a warning in **AI Status**. The UI does not crash.

## EU Note

Qwen Image 2.1 Turbo is currently **not available through EU in-region routing**. If you are in the EU, confirm whether OpenRouter can route the request to a non-EU endpoint before enabling enhancement.

## Model Choice

| Model | Role | Cost |
| --- | --- | --- |
| `qwen/qwen-image-2.1-turbo` | Default. Faster and lower cost. | from $0.0184/image |
| Qwen Image Pro | Higher fidelity, slower and more expensive. | about $0.046/image |

This app uses Turbo by default.

## Testing

```bash
pytest
```

Tests cover:

- validation size bounds and file types
- square crop and oversized-image downscale
- diffusion output shape, dtype, and determinism
- pastel saturation/lightness shift
- die-cut white border and transparent background
- mocked Qwen request construction and Pillow fallback

## License

MIT. See [LICENSE](LICENSE).
