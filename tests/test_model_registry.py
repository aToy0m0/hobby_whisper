from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from whisper_server.model_registry import load_registry


def write_config(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_registry_returns_valid_models_and_default(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "tiny.pt").write_bytes(b"checkpoint")
    config_path = models_dir / "models.json"
    write_config(
        config_path,
        {
            "default": "tiny",
            "models": [{"id": "tiny", "label": "Tiny", "file": "tiny.pt"}],
        },
    )

    registry = load_registry(config_path, models_dir)

    assert registry.warnings == ()
    assert registry.default_id == "tiny"
    assert len(registry.models) == 1
    assert registry.models[0].path == (models_dir / "tiny.pt").resolve()


def test_missing_config_reports_warning(tmp_path: Path) -> None:
    registry = load_registry(tmp_path / "models.json", tmp_path)

    assert registry.models == ()
    assert registry.default_id is None
    assert any("models.json" in warning for warning in registry.warnings)


def test_broken_json_reports_warning(tmp_path: Path) -> None:
    config_path = tmp_path / "models.json"
    config_path.write_text("{", encoding="utf-8")

    registry = load_registry(config_path, tmp_path)

    assert registry.models == ()
    assert any("JSON" in warning for warning in registry.warnings)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"models": "tiny"},
        {"models": [{"id": "tiny", "label": "Tiny"}]},
        {"models": [{"id": "tiny", "label": "Tiny", "file": 123}]},
    ],
)
def test_invalid_schema_reports_warning(tmp_path: Path, payload: object) -> None:
    config_path = tmp_path / "models.json"
    write_config(config_path, payload)

    registry = load_registry(config_path, tmp_path)

    assert registry.models == ()
    assert registry.warnings


def test_duplicate_id_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "a.pt").write_bytes(b"a")
    (tmp_path / "b.pt").write_bytes(b"b")
    config_path = tmp_path / "models.json"
    write_config(
        config_path,
        {
            "models": [
                {"id": "same", "label": "A", "file": "a.pt"},
                {"id": "same", "label": "B", "file": "b.pt"},
            ]
        },
    )

    registry = load_registry(config_path, tmp_path)

    assert [entry.label for entry in registry.models] == ["A"]
    assert any("重複" in warning for warning in registry.warnings)


@pytest.mark.parametrize("file_name", ["../secret.pt", "subdir/model.pt", "/models/model.pt"])
def test_rejects_unsafe_model_file_paths(tmp_path: Path, file_name: str) -> None:
    config_path = tmp_path / "models.json"
    write_config(
        config_path,
        {"models": [{"id": "bad", "label": "Bad", "file": file_name}]},
    )

    registry = load_registry(config_path, tmp_path)

    assert registry.models == ()
    assert registry.warnings


def test_rejects_symlink_pointing_outside_models_dir(tmp_path: Path) -> None:
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"checkpoint")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    link = models_dir / "linked.pt"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is not available: {exc}")

    config_path = models_dir / "models.json"
    write_config(
        config_path,
        {"models": [{"id": "linked", "label": "Linked", "file": "linked.pt"}]},
    )

    registry = load_registry(config_path, models_dir)

    assert registry.models == ()
    assert any("models ディレクトリ外" in warning for warning in registry.warnings)


def test_missing_model_file_is_not_selectable(tmp_path: Path) -> None:
    config_path = tmp_path / "models.json"
    write_config(
        config_path,
        {"models": [{"id": "missing", "label": "Missing", "file": "missing.pt"}]},
    )

    registry = load_registry(config_path, tmp_path)

    assert registry.models == ()
    assert any("見つかりません" in warning for warning in registry.warnings)


def test_invalid_default_reports_warning_without_fallback(tmp_path: Path) -> None:
    (tmp_path / "tiny.pt").write_bytes(b"checkpoint")
    config_path = tmp_path / "models.json"
    write_config(
        config_path,
        {
            "default": "missing",
            "models": [{"id": "tiny", "label": "Tiny", "file": "tiny.pt"}],
        },
    )

    registry = load_registry(config_path, tmp_path)

    assert registry.default_id is None
    assert any("default" in warning for warning in registry.warnings)
