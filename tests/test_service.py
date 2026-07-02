from __future__ import annotations

import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import whisper_server.service as service
from whisper_server.model_registry import ModelEntry, Registry
from whisper_server.service import ServiceError, list_models, transcribe_base64, transcribe_file


@pytest.fixture(autouse=True)
def reset_service_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WHISPER_MAX_UPLOAD_MB", raising=False)
    monkeypatch.delenv("WHISPER_MAX_CONCURRENCY", raising=False)
    monkeypatch.delenv("WHISPER_QUEUE_TIMEOUT_SEC", raising=False)
    service._reset_runtime_state_for_tests()


def patch_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    default_id: str | None = "tiny",
    models: tuple[ModelEntry, ...] | None = None,
) -> ModelEntry:
    entry = ModelEntry(id="tiny", label="Tiny", path=(tmp_path / "tiny.pt").resolve())
    entry.path.write_bytes(b"checkpoint")
    registry = Registry(models=models if models is not None else (entry,), warnings=(), default_id=default_id)
    monkeypatch.setattr(service, "load_registry", lambda _config_path, _models_dir: registry)
    return entry


class GuardedModel:
    def __init__(self, *, delay_sec: float = 0.02) -> None:
        self.delay_sec = delay_sec
        self._state_lock = threading.Lock()
        self.in_use = False

    def transcribe(self, _path: str, **options: object) -> dict[str, object]:
        with self._state_lock:
            if self.in_use:
                raise RuntimeError("concurrent transcribe detected")
            self.in_use = True
        try:
            time.sleep(self.delay_sec)
            return {"text": "ok", "segments": [], "language": options.get("language")}
        finally:
            with self._state_lock:
                self.in_use = False


def test_list_models_exposes_default_without_loading_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tiny.pt").write_bytes(b"checkpoint")
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps({"default": "tiny", "models": [{"id": "tiny", "label": "Tiny", "file": "tiny.pt"}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("WHISPER_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("WHISPER_MODELS_CONFIG", str(config_path))

    assert list_models()["default"] == "tiny"


def test_transcribe_base64_rejects_invalid_base64() -> None:
    with pytest.raises(ServiceError, match="invalid base64"):
        transcribe_base64(audio_base64="not base64!", filename="audio.wav")


def test_transcribe_file_serializes_shared_model_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("WHISPER_MAX_CONCURRENCY", "8")
    model = GuardedModel()
    monkeypatch.setattr(service, "load_model", lambda _entry: model)

    def run_once() -> dict[str, object]:
        return transcribe_file(io.BytesIO(b"audio"), filename="audio.wav", model_id="tiny")

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _index: run_once(), range(8)))

    assert [result["text"] for result in results] == ["ok"] * 8


def test_transcribe_file_loads_same_model_once_under_concurrent_first_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("WHISPER_MAX_CONCURRENCY", "8")
    load_count = 0
    load_count_lock = threading.Lock()

    def fake_load_model(_entry: ModelEntry) -> GuardedModel:
        nonlocal load_count
        time.sleep(0.03)
        with load_count_lock:
            load_count += 1
        return GuardedModel()

    monkeypatch.setattr(service, "load_model", fake_load_model)

    def run_once() -> dict[str, object]:
        return transcribe_file(io.BytesIO(b"audio"), filename="audio.wav", model_id="tiny")

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _index: run_once(), range(8)))

    assert load_count == 1


def test_transcribe_file_rejects_when_server_is_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("WHISPER_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("WHISPER_QUEUE_TIMEOUT_SEC", "0.01")
    started = threading.Event()
    release = threading.Event()

    class BlockingModel:
        def transcribe(self, _path: str, **_options: object) -> dict[str, object]:
            started.set()
            release.wait(timeout=1)
            return {"text": "ok", "segments": [], "language": None}

    monkeypatch.setattr(service, "load_model", lambda _entry: BlockingModel())

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(transcribe_file, io.BytesIO(b"audio"), filename="audio.wav", model_id="tiny")
        assert started.wait(timeout=1)
        with pytest.raises(ServiceError) as exc_info:
            transcribe_file(io.BytesIO(b"audio"), filename="audio.wav", model_id="tiny")
        release.set()
        first.result(timeout=1)

    assert exc_info.value.status_code == 503
    assert str(exc_info.value) == "server is busy"


def test_transcribe_file_converts_unexpected_transcription_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)

    class FailingModel:
        def transcribe(self, _path: str, **_options: object) -> dict[str, object]:
            raise RuntimeError("ffmpeg leaked detail")

    monkeypatch.setattr(service, "load_model", lambda _entry: FailingModel())

    with pytest.raises(ServiceError) as exc_info:
        transcribe_file(io.BytesIO(b"audio"), filename="audio.wav", model_id="tiny")

    assert exc_info.value.status_code == 500
    assert str(exc_info.value) == "transcription failed"
    assert "ffmpeg leaked detail" not in str(exc_info.value)


def test_transcribe_file_rejects_upload_over_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("WHISPER_MAX_UPLOAD_MB", "1")

    with pytest.raises(ServiceError) as exc_info:
        transcribe_file(io.BytesIO(b"x" * (1024 * 1024 + 1)), filename="big.wav", model_id="tiny")

    assert exc_info.value.status_code == 413


def test_transcribe_base64_rejects_decoded_audio_over_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("WHISPER_MAX_UPLOAD_MB", "1")
    payload = base64.b64encode(b"x" * (1024 * 1024 + 1)).decode("ascii")

    with pytest.raises(ServiceError) as exc_info:
        transcribe_base64(audio_base64=payload, filename="big.wav", model_id="tiny")

    assert exc_info.value.status_code == 413


def test_transcribe_base64_accepts_wrapped_base64(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_registry(monkeypatch, tmp_path)
    monkeypatch.setattr(service, "load_model", lambda _entry: GuardedModel(delay_sec=0))

    result = transcribe_base64(audio_base64="YXV\nkaW8=", filename="audio.wav", model_id="tiny")

    assert result["text"] == "ok"


def test_select_model_rejects_empty_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "load_registry", lambda _config_path, _models_dir: Registry((), (), None))

    with pytest.raises(ServiceError) as exc_info:
        service._select_model(None)

    assert exc_info.value.status_code == 503


def test_select_model_rejects_missing_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_registry(monkeypatch, tmp_path, default_id=None)

    with pytest.raises(ServiceError) as exc_info:
        service._select_model(None)

    assert exc_info.value.status_code == 503


def test_select_model_rejects_unknown_model_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_registry(monkeypatch, tmp_path)

    with pytest.raises(ServiceError) as exc_info:
        service._select_model("missing")

    assert exc_info.value.status_code == 404


def test_select_model_accepts_explicit_model_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = patch_registry(monkeypatch, tmp_path, default_id=None)

    assert service._select_model("tiny") == entry
