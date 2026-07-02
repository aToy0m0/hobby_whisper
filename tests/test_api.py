from __future__ import annotations

import base64

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")
TestClient = fastapi_testclient.TestClient

import whisper_server.api as api
import whisper_server.service as service
from whisper_server.model_registry import ModelEntry, Registry
from whisper_server.service import ServiceError


@pytest.fixture(autouse=True)
def reset_service_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WHISPER_MAX_UPLOAD_MB", raising=False)
    monkeypatch.delenv("WHISPER_MAX_CONCURRENCY", raising=False)
    monkeypatch.delenv("WHISPER_QUEUE_TIMEOUT_SEC", raising=False)
    service._reset_runtime_state_for_tests()


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app)


def patch_registry(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    model_path = (tmp_path / "tiny.pt").resolve()
    model_path.write_bytes(b"checkpoint")
    registry = Registry(
        models=(ModelEntry(id="tiny", label="Tiny", path=model_path),),
        warnings=(),
        default_id="tiny",
    )
    monkeypatch.setattr(service, "load_registry", lambda _config_path, _models_dir: registry)


def test_health_returns_200(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_api_models_schema(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api,
        "list_models",
        lambda: {"default": "tiny", "warnings": [], "models": [{"id": "tiny", "label": "Tiny", "file": "tiny.pt"}]},
    )

    response = client.get("/api/models")

    assert response.status_code == 200
    body = response.json()
    assert body["default"] == "tiny"
    assert body["warnings"] == []
    assert body["models"][0]["id"] == "tiny"


@pytest.mark.parametrize("status_code", [400, 404, 413, 503])
def test_service_error_status_mapping(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    def fail(**_kwargs):
        raise ServiceError("mapped error", status_code=status_code)

    monkeypatch.setattr(api, "transcribe_base64", fail)

    response = client.post(
        "/api/transcriptions/base64",
        json={"audio_base64": "YXVkaW8=", "filename": "audio.wav"},
    )

    assert response.status_code == status_code
    assert response.json() == {"detail": "mapped error"}


def test_transcriptions_rejects_missing_filename(client: TestClient) -> None:
    response = client.post(
        "/api/transcriptions",
        files={"file": ("", b"audio", "audio/wav")},
    )

    assert response.status_code == 400


def test_transcriptions_rejects_multipart_upload_over_limit(
    client: TestClient,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("WHISPER_MAX_UPLOAD_MB", "1")

    response = client.post(
        "/api/transcriptions",
        files={"file": ("big.wav", b"x" * (1024 * 1024 + 1), "audio/wav")},
    )

    assert response.status_code == 413


def test_transcriptions_rejects_base64_upload_over_limit(
    client: TestClient,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("WHISPER_MAX_UPLOAD_MB", "1")
    payload = base64.b64encode(b"x" * (1024 * 1024 + 1)).decode("ascii")

    response = client.post(
        "/api/transcriptions/base64",
        json={"audio_base64": payload, "filename": "big.wav"},
    )

    assert response.status_code == 413
