import asyncio
import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

import florence_2_runner.app as runner_app
from florence_2_runner.settings import RunnerSettings


def _png_data_url() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), color=(255, 0, 0)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _fake_result(request, _settings):
    return {
        "id": "florence-2_test_1",
        "status": "success",
        "capability": "florence-2",
        "mode": "local-direct",
        "model": request.model,
        "prompt": request.prompt,
        "response": "a red square",
        "image": {"source": "data_url", "width": 2, "height": 2, "bytes": 79},
        "usage": {"images": 1, "work_units": 1, "elapsed_seconds": 0.01},
    }


def _client(monkeypatch, tmp_path):
    monkeypatch.setattr(runner_app, "startup_error", None)
    monkeypatch.setattr(
        runner_app,
        "settings",
        RunnerSettings(
            device="cpu",
            work_dir=tmp_path,
            model_cache_dir=tmp_path / "models",
            preload_model_on_startup=False,
        ),
    )
    monkeypatch.setattr(runner_app, "run_florence_analysis", _fake_result)
    return TestClient(runner_app.app)


def test_florence_2_runner_startup_preloads_model(monkeypatch, tmp_path):
    preload_calls = []

    def fake_runtime_ready(settings):
        return {
            "cuda_available": False,
            "torch_version": "test-torch",
            "cuda_device_count": 0,
            "cuda_device_name": None,
        }

    def fake_preload(settings):
        preload_calls.append(settings.default_model)
        return {
            "model_loaded": True,
            "model": settings.default_model,
            "hf_model": settings.default_hf_model,
            "device": settings.device,
        }

    monkeypatch.setattr(
        runner_app,
        "settings",
        RunnerSettings(device="cpu", work_dir=tmp_path, model_cache_dir=tmp_path / "models"),
    )
    monkeypatch.setattr(runner_app, "startup_error", None)
    monkeypatch.setattr(runner_app, "runtime_facts", {"cuda_available": False})
    monkeypatch.setattr(runner_app, "model_facts", {"model_loaded": False})
    monkeypatch.setattr(runner_app, "assert_runtime_ready", fake_runtime_ready)
    monkeypatch.setattr(runner_app, "preload_florence_model", fake_preload)

    asyncio.run(runner_app.startup())

    assert preload_calls == ["florence-2-large"]
    response = runner_app.healthz()
    assert response.status_code == 200
    assert response.body
    assert b'"model_loaded":true' in response.body
    assert b'"hf_model":"microsoft/Florence-2-large"' in response.body


def test_florence_2_runner_options_and_models(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)

    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["object"] == "list"
    assert models.json()["data"][0]["id"] == "florence-2-large"

    options = client.get("/openai:vision/options")
    assert options.status_code == 200
    body = options.json()
    assert "openai-chat-completions-vision@v1" in body["modes"]
    assert body["endpoints"]["chat_completions"] == "POST /v1/chat/completions"
    assert body["work_units"]["response_header"] == "X-Livepeer-Work-Units"


def test_florence_2_runner_openai_chat_completions(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "florence-2-large",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<CAPTION>"},
                        {"type": "image_url", "image_url": {"url": _png_data_url()}},
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200
    assert response.headers["x-livepeer-work-units"] == "1"
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "a red square"
    assert body["analysis"]["results"][0]["prompt"] == "<CAPTION>"


def test_florence_2_runner_vision_analyze(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)

    response = client.post(
        "/v1/vision/analyze",
        json={"image": _png_data_url(), "prompt": "<OCR>", "model": "florence-2-base"},
    )

    assert response.status_code == 200
    assert response.headers["x-livepeer-work-units"] == "1"
    body = response.json()
    assert body["response"] == "a red square"
    assert body["model"] == "florence-2-base"
    assert body["results"][0]["prompt"] == "<OCR>"


def test_florence_2_runner_vision_analyze_accepts_structured_input_contract(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)

    response = client.post(
        "/v1/vision/analyze",
        json={
            "model": "florence-2-large",
            "input": {"type": "image_base64", "data": _png_data_url().split(",", 1)[1]},
            "task": "caption",
            "text": "Describe this image.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["task"] == "caption"
    assert body["x_livepeer"]["capability"] == "florence-2"


def test_florence_2_runner_infer_lmm_compatibility(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)

    response = client.post(
        "/infer/lmm/florence-2-large",
        json={
            "image": {"type": "data_url", "value": _png_data_url()},
            "prompt": "<DETAILED_CAPTION>",
        },
    )

    assert response.status_code == 200
    assert response.headers["x-livepeer-work-units"] == "1"
    assert response.json() == {
        "response": "a red square",
        "model_id": "florence-2-large",
        "prompt": "<DETAILED_CAPTION>",
    }
