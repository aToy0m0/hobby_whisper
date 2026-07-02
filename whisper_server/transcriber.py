from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whisper_server.model_registry import ModelEntry


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    segments: tuple[Segment, ...]
    language: str | None
    elapsed_sec: float


def load_model(entry: ModelEntry) -> Any:
    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return whisper.load_model(str(entry.path), device=device)


def transcribe(model: Any, audio_path: Path, language: str | None) -> TranscriptionResult:
    started = time.perf_counter()
    options: dict[str, Any] = {}
    if language:
        options["language"] = language

    raw = model.transcribe(str(audio_path), **options)
    elapsed = time.perf_counter() - started

    segments = tuple(
        Segment(
            start=float(segment.get("start", 0.0)),
            end=float(segment.get("end", 0.0)),
            text=str(segment.get("text", "")).strip(),
        )
        for segment in raw.get("segments", [])
    )

    return TranscriptionResult(
        text=str(raw.get("text", "")).strip(),
        segments=segments,
        language=_normalize_language(raw.get("language")),
        elapsed_sec=elapsed,
    )


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def render_timestamped_text(result: TranscriptionResult) -> str:
    lines = [
        f"[{format_timestamp(segment.start)} - {format_timestamp(segment.end)}] {segment.text}"
        for segment in result.segments
    ]
    return "\n".join(lines)


def _normalize_language(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
