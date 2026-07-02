from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelEntry:
    id: str
    label: str
    path: Path


@dataclass(frozen=True)
class Registry:
    models: tuple[ModelEntry, ...]
    warnings: tuple[str, ...]
    default_id: str | None


def load_registry(config_path: Path, models_dir: Path) -> Registry:
    config_path = config_path.expanduser()
    models_dir = models_dir.expanduser().resolve()
    warnings: list[str] = []

    if not config_path.exists():
        return Registry(
            models=(),
            warnings=(
                f"models.json が見つかりません: {config_path}",
                "README の手順に従い、models/models.json と .pt ファイルを配置してください。",
            ),
            default_id=None,
        )

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return Registry(
            models=(),
            warnings=(f"models.json の JSON が壊れています: {exc}",),
            default_id=None,
        )
    except OSError as exc:
        return Registry(
            models=(),
            warnings=(f"models.json を読み込めません: {exc}",),
            default_id=None,
        )

    if not isinstance(raw, dict):
        return Registry(models=(), warnings=("models.json のルートはオブジェクトである必要があります。",), default_id=None)

    default_id = _optional_str(raw.get("default"))
    models_value = raw.get("models")
    if not isinstance(models_value, list):
        return Registry(models=(), warnings=("models.json の models は配列である必要があります。",), default_id=None)

    entries: list[ModelEntry] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(models_value):
        prefix = f"models[{index}]"
        if not isinstance(item, dict):
            warnings.append(f"{prefix}: オブジェクトではないため無視しました。")
            continue

        model_id = _required_str(item.get("id"))
        label = _required_str(item.get("label"))
        file_name = _required_str(item.get("file"))

        if model_id is None or label is None or file_name is None:
            warnings.append(f"{prefix}: id, label, file は空でない文字列が必須です。")
            continue

        if model_id in seen_ids:
            warnings.append(f"{prefix}: id が重複しています: {model_id}")
            continue
        seen_ids.add(model_id)

        try:
            model_path = _resolve_model_file(models_dir, file_name)
        except ValueError as exc:
            warnings.append(f"{prefix}: {exc}")
            continue

        if not model_path.is_file():
            warnings.append(f"{prefix}: ファイルが見つかりません: {file_name}")
            continue

        entries.append(ModelEntry(id=model_id, label=label, path=model_path))

    valid_ids = {entry.id for entry in entries}
    if default_id is not None and default_id not in valid_ids:
        warnings.append(f"default に指定されたモデルが有効ではありません: {default_id}")
        default_id = None

    if not entries:
        warnings.append("有効なモデルがありません。.pt ファイルの配置と models.json を確認してください。")

    return Registry(models=tuple(entries), warnings=tuple(warnings), default_id=default_id)


def _required_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return _required_str(value)


def _resolve_model_file(models_dir: Path, file_name: str) -> Path:
    raw = Path(file_name)
    if raw.is_absolute():
        raise ValueError("file に絶対パスは指定できません。")
    if any(part == ".." for part in raw.parts):
        raise ValueError("file に .. は指定できません。")
    if len(raw.parts) != 1:
        raise ValueError("file は models ディレクトリ直下のファイル名だけを指定してください。")
    model_path = (models_dir / raw).resolve()
    if not model_path.is_relative_to(models_dir):
        raise ValueError("file が models ディレクトリ外を指しています。")
    return model_path
