from __future__ import annotations

from whisper_server.transcriber import Segment, TranscriptionResult, format_timestamp, render_timestamped_text


def test_format_timestamp_clamps_negative_values() -> None:
    assert format_timestamp(-1) == "00:00:00"


def test_format_timestamp_formats_hours_minutes_seconds() -> None:
    assert format_timestamp(3661.9) == "01:01:01"


def test_render_timestamped_text() -> None:
    result = TranscriptionResult(
        text="hello",
        segments=(Segment(start=0, end=3, text="hello"), Segment(start=3, end=65, text="world")),
        language="en",
        elapsed_sec=1.2,
    )

    assert render_timestamped_text(result) == "[00:00:00 - 00:00:03] hello\n[00:00:03 - 00:01:05] world"
