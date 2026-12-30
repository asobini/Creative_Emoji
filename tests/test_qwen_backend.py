"""Mocked tests for the OpenRouter Qwen backend and UI fallback."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from app import process_uploads
from src.qwen_backend import (
    API_URL,
    DEFAULT_PROMPT,
    MODEL_ENDPOINTS_URL,
    MODEL_ID,
    QwenBackendError,
    build_request_body,
    enhance_with_qwen,
    load_env_file,
    load_qwen_model,
    resolve_api_key,
)
from tests.conftest import make_rgba_image


def _png_bytes(color=(255, 120, 160, 255)) -> bytes:
    buffer = BytesIO()
    make_rgba_image((96, 96), color=color, circle=False).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_png(path: Path, size=(120, 90)) -> Path:
    make_rgba_image(size, color=(20, 180, 90, 255)).save(path)
    return path


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text="", content=b""):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else ("" if payload is None else str(payload))
        self.content = content

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_build_request_body_includes_required_fields(tmp_path: Path):
    paths = [
        str(_write_png(tmp_path / "a.png")),
        str(_write_png(tmp_path / "b.png", size=(160, 100))),
        str(_write_png(tmp_path / "c.png", size=(100, 140))),
    ]
    body = build_request_body(paths)
    assert body["model"] == MODEL_ID
    assert body["prompt"] == DEFAULT_PROMPT
    assert "details from all of them" in body["prompt"]
    assert "one new coherent image" in body["prompt"]
    assert "Do not overlay, blend, diffuse" in body["prompt"]
    assert "funny die-cut sticker" in body["prompt"]
    assert body["background"] == "transparent"
    assert body["output_format"] == "png"
    assert body["aspect_ratio"] == "1:1"
    assert body["provider"]["only"] == ["alibaba"]
    assert body["provider"]["allow_fallbacks"] is False
    assert body["response_format"] == "url"
    assert len(body["input_references"]) == 3
    for item in body["input_references"]:
        assert item["type"] == "image_url"
        assert item["image_url"]["url"].startswith("data:image/png;base64,")


def test_load_qwen_model_reads_model_endpoint(monkeypatch):
    captured = {}

    def fake_get(url, timeout=None):
        captured["url"] = url
        captured["timeout"] = timeout
        return FakeResponse(
            payload={
                "id": MODEL_ID,
                "endpoints": [{"provider_tag": "alibaba", "provider_slug": "alibaba"}],
            }
        )

    monkeypatch.setattr("src.qwen_backend.requests.get", fake_get)
    model = load_qwen_model()
    assert captured["url"] == MODEL_ENDPOINTS_URL
    assert model["id"] == MODEL_ID
    assert model["generation_url"] == API_URL
    assert model["provider"] == "alibaba"


def test_enhance_with_qwen_posts_expected_payload(tmp_path: Path, monkeypatch):
    path = str(_write_png(tmp_path / "emoji.png"))
    captured = {}

    def fake_post(url, headers=None, data=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json.loads(data)
        captured["timeout"] = timeout
        encoded = base64.b64encode(_png_bytes()).decode("ascii")
        return FakeResponse(payload={"data": [{"b64_json": encoded}]})

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("src.qwen_backend.requests.post", fake_post)
    monkeypatch.setattr(
        "src.qwen_backend.load_qwen_model",
        lambda timeout=30: {
            "id": MODEL_ID,
            "generation_url": API_URL,
            "provider": "alibaba",
        },
    )

    image = enhance_with_qwen([path])
    assert image.mode == "RGBA"
    assert captured["url"] == API_URL
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["timeout"] == 120
    assert captured["json"]["model"] == "qwen/qwen-image-2.1-turbo"
    assert captured["json"]["provider"]["only"] == ["alibaba"]
    assert captured["json"]["provider"]["allow_fallbacks"] is False
    assert captured["json"]["response_format"] == "url"
    assert captured["json"]["background"] == "transparent"
    assert captured["json"]["aspect_ratio"] == "1:1"
    assert len(captured["json"]["input_references"]) == 1


def test_missing_api_key_raises(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("src.qwen_backend.ENV_FILE", tmp_path / "missing.env")
    path = str(_write_png(tmp_path / "emoji.png"))
    with pytest.raises(QwenBackendError, match="OPENROUTER_API_KEY"):
        enhance_with_qwen([path])


def test_loads_api_key_from_env_file(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('OPENROUTER_API_KEY="file-key"\n', encoding="utf-8")
    monkeypatch.setattr("src.qwen_backend.ENV_FILE", env_file)
    load_env_file(env_file)
    monkeypatch.setenv("OPENROUTER_API_KEY", "file-key")
    assert resolve_api_key() == "file-key"


def test_non_200_includes_response_body(tmp_path: Path, monkeypatch):
    path = str(_write_png(tmp_path / "emoji.png"))

    def fake_post(url, headers=None, data=None, timeout=None):
        return FakeResponse(status_code=401, text='{"error":{"message":"bad key"}}')

    monkeypatch.setenv("OPENROUTER_API_KEY", "bad-key")
    monkeypatch.setattr("src.qwen_backend.requests.post", fake_post)
    monkeypatch.setattr(
        "src.qwen_backend.load_qwen_model",
        lambda timeout=30: {
            "id": MODEL_ID,
            "generation_url": API_URL,
            "provider": "alibaba",
        },
    )
    with pytest.raises(QwenBackendError, match="bad key"):
        enhance_with_qwen([path])


def test_enhance_with_qwen_downloads_url_response(tmp_path: Path, monkeypatch):
    path = str(_write_png(tmp_path / "emoji.png"))
    png = _png_bytes()

    def fake_post(url, headers=None, data=None, timeout=None):
        return FakeResponse(payload={"data": [{"url": "https://example.test/sticker.png"}]})

    def fake_get(url, timeout=None):
        assert url == "https://example.test/sticker.png"
        response = FakeResponse(content=png)
        response.raise_for_status = lambda: None
        return response

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("src.qwen_backend.requests.post", fake_post)
    monkeypatch.setattr("src.qwen_backend.requests.get", fake_get)
    monkeypatch.setattr(
        "src.qwen_backend.load_qwen_model",
        lambda timeout=30: {
            "id": MODEL_ID,
            "generation_url": API_URL,
            "provider": "alibaba",
        },
    )

    image = enhance_with_qwen([path])
    assert image.mode == "RGBA"


def test_ui_falls_back_when_api_key_missing(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("src.qwen_backend.ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(
        "app.load_qwen_into_app",
        lambda: {
            "id": MODEL_ID,
            "generation_url": API_URL,
            "provider": "alibaba",
        },
    )
    path = str(_write_png(tmp_path / "emoji.png", size=(120, 120)))
    sticker, status, ai_status = process_uploads(path, None, None, True)
    assert sticker.mode == "RGBA"
    assert "Pillow fast path" in status or "Pillow fast path" in ai_status
    assert "OPENROUTER_API_KEY" in ai_status
    assert sticker.getpixel((0, 0))[3] == 0


def test_ui_uses_qwen_result_when_call_succeeds(tmp_path: Path, monkeypatch):
    path = str(_write_png(tmp_path / "emoji.png", size=(120, 120)))
    generated = make_rgba_image((64, 64), color=(250, 200, 210, 0), circle=False)

    def fake_enhance(image_paths, prompt=None, api_key=None, model=None):
        assert image_paths == [path]
        assert model["id"] == MODEL_ID
        return generated

    monkeypatch.setattr(
        "app.load_qwen_into_app",
        lambda: {
            "id": MODEL_ID,
            "generation_url": API_URL,
            "provider": "alibaba",
        },
    )
    monkeypatch.setattr("app.enhance_with_qwen", fake_enhance)
    sticker, status, ai_status = process_uploads(path, None, None, True)
    assert sticker is generated
    assert MODEL_ID in status
    assert "succeeded" in ai_status
    assert API_URL in ai_status
