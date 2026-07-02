from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from whisper_server.service import list_models, transcribe_base64


mcp = FastMCP(
    "Whisper Transcription",
    host="0.0.0.0",
    port=8001,
    json_response=True,
    stateless_http=True,
)


@mcp.tool()
def list_whisper_models() -> dict[str, Any]:
    """List configured Whisper models and registry warnings."""
    return list_models()


@mcp.tool()
def transcribe_audio_base64(
    audio_base64: str,
    filename: str,
    model_id: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe an audio file provided as standard base64 bytes."""
    return transcribe_base64(
        audio_base64=audio_base64,
        filename=filename,
        model_id=model_id,
        language=language,
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
