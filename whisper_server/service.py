from __future__ import annotations

import base64
import binascii
import logging
import os
import tempfile
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

from whisper_server.model_registry import ModelEntry, load_registry
from whisper_server.transcriber import load_model, render_timestamped_text, transcribe


LOGGER = logging.getLogger(__name__)
CHUNK_SIZE = 1024 * 1024
MODEL_CACHE_MAX_SIZE = 4


class ServiceError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class _ModelRuntime:
    model: object
    lock: threading.Lock


_model_cache_lock = threading.RLock()
_model_cache: OrderedDict[str, _ModelRuntime] = OrderedDict()
_model_locks: dict[str, threading.Lock] = {}
_semaphore_lock = threading.Lock()
_semaphore_config: tuple[int] | None = None
_transcribe_semaphore: threading.BoundedSemaphore | None = None


def get_models_dir() -> Path:
    return Path(os.environ.get("WHISPER_MODELS_DIR", "/models"))


def get_config_path() -> Path:
    models_dir = get_models_dir()
    return Path(os.environ.get("WHISPER_MODELS_CONFIG", str(models_dir / "models.json")))


def get_max_upload_bytes() -> int:
    return _positive_int_from_env("WHISPER_MAX_UPLOAD_MB", 200) * 1024 * 1024


def get_max_upload_base64_length() -> int:
    return (get_max_upload_bytes() * 4 // 3) + 4096


def get_max_concurrency() -> int:
    return _positive_int_from_env("WHISPER_MAX_CONCURRENCY", 2)


def get_queue_timeout_sec() -> float:
    return _positive_float_from_env("WHISPER_QUEUE_TIMEOUT_SEC", 30.0)


def list_models() -> dict[str, object]:
    registry = load_registry(get_config_path(), get_models_dir())
    return {
        "default": registry.default_id,
        "warnings": list(registry.warnings),
        "models": [
            {
                "id": entry.id,
                "label": entry.label,
                "file": entry.path.name,
            }
            for entry in registry.models
        ],
    }


def transcribe_file(
    source: BinaryIO,
    *,
    filename: str,
    model_id: str | None = None,
    language: str | None = None,
) -> dict[str, object]:
    if not filename.strip():
        raise ServiceError("filename is required")

    entry = _select_model(model_id)
    suffix = Path(filename).suffix or ".audio"
    max_upload_bytes = get_max_upload_bytes()

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = Path(temp_file.name)
            total_size = 0
            while chunk := source.read(CHUNK_SIZE):
                total_size += len(chunk)
                if total_size > max_upload_bytes:
                    raise ServiceError("upload exceeds WHISPER_MAX_UPLOAD_MB", status_code=413)
                temp_file.write(chunk)

        if temp_path.stat().st_size == 0:
            raise ServiceError("audio file is empty")

        try:
            with _transcribe_slot():
                runtime = _get_model_runtime(entry)
                with runtime.lock:
                    result = transcribe(runtime.model, temp_path, language)
        except ServiceError:
            raise
        except Exception as exc:  # noqa: BLE001 - details go to logs, not HTTP responses.
            LOGGER.exception("Transcription failed for model_id=%s filename=%s", entry.id, filename)
            raise ServiceError("transcription failed", status_code=500) from exc

        return _result_payload(entry, result)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def transcribe_base64(
    *,
    audio_base64: str,
    filename: str,
    model_id: str | None = None,
    language: str | None = None,
) -> dict[str, object]:
    stripped_base64 = "".join(audio_base64.split())
    if len(stripped_base64) > get_max_upload_base64_length():
        raise ServiceError("audio_base64 exceeds WHISPER_MAX_UPLOAD_MB", status_code=413)

    try:
        audio_bytes = base64.b64decode(stripped_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ServiceError(f"audio_base64 is invalid base64: {exc}") from exc

    if len(audio_bytes) > get_max_upload_bytes():
        raise ServiceError("decoded audio exceeds WHISPER_MAX_UPLOAD_MB", status_code=413)

    with tempfile.SpooledTemporaryFile(max_size=min(get_max_upload_bytes(), 16 * 1024 * 1024)) as source:
        source.write(audio_bytes)
        source.seek(0)
        return transcribe_file(source, filename=filename, model_id=model_id, language=language)


def _select_model(model_id: str | None) -> ModelEntry:
    registry = load_registry(get_config_path(), get_models_dir())
    if not registry.models:
        warning_text = " / ".join(registry.warnings) if registry.warnings else "no usable models"
        raise ServiceError(f"no usable Whisper models: {warning_text}", status_code=503)

    selected_id = model_id.strip() if isinstance(model_id, str) and model_id.strip() else None
    if selected_id is None:
        if registry.default_id is None:
            raise ServiceError("default model is not configured or is invalid", status_code=503)
        selected_id = registry.default_id

    for entry in registry.models:
        if entry.id == selected_id:
            return entry

    raise ServiceError(f"unknown or unavailable model_id: {selected_id}", status_code=404)


def _get_model_runtime(entry: ModelEntry) -> _ModelRuntime:
    path_text = str(entry.path)
    with _model_cache_lock:
        cached = _model_cache.get(path_text)
        if cached is not None:
            _model_cache.move_to_end(path_text)
            return cached
        model_lock = _model_locks.setdefault(path_text, threading.Lock())

    with model_lock:
        with _model_cache_lock:
            cached = _model_cache.get(path_text)
            if cached is not None:
                _model_cache.move_to_end(path_text)
                return cached

        loaded_model = load_model(entry)
        runtime = _ModelRuntime(model=loaded_model, lock=model_lock)

        with _model_cache_lock:
            _model_cache[path_text] = runtime
            _model_cache.move_to_end(path_text)
            while len(_model_cache) > MODEL_CACHE_MAX_SIZE:
                _model_cache.popitem(last=False)
            return runtime


@contextmanager
def _transcribe_slot() -> Iterator[None]:
    semaphore = _get_transcribe_semaphore()
    acquired = semaphore.acquire(timeout=get_queue_timeout_sec())
    if not acquired:
        raise ServiceError("server is busy", status_code=503)
    try:
        yield
    finally:
        semaphore.release()


def _get_transcribe_semaphore() -> threading.BoundedSemaphore:
    global _semaphore_config, _transcribe_semaphore

    config = (get_max_concurrency(),)
    with _semaphore_lock:
        if _transcribe_semaphore is None or _semaphore_config != config:
            _transcribe_semaphore = threading.BoundedSemaphore(config[0])
            _semaphore_config = config
        return _transcribe_semaphore


def _positive_int_from_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ServiceError(f"{name} must be a positive integer", status_code=500) from exc
    if value <= 0:
        raise ServiceError(f"{name} must be a positive integer", status_code=500)
    return value


def _positive_float_from_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ServiceError(f"{name} must be a positive number", status_code=500) from exc
    if value <= 0:
        raise ServiceError(f"{name} must be a positive number", status_code=500)
    return value


def _reset_runtime_state_for_tests() -> None:
    global _semaphore_config, _transcribe_semaphore

    with _model_cache_lock:
        _model_cache.clear()
        _model_locks.clear()
    with _semaphore_lock:
        _semaphore_config = None
        _transcribe_semaphore = None


def _result_payload(entry: ModelEntry, result: object) -> dict[str, object]:
    return {
        "model": {
            "id": entry.id,
            "label": entry.label,
            "file": entry.path.name,
        },
        "text": result.text,
        "timestamped_text": render_timestamped_text(result),
        "language": result.language,
        "elapsed_sec": result.elapsed_sec,
        "segments": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
            }
            for segment in result.segments
        ],
    }
