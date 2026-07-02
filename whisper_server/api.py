from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from whisper_server.service import (
    ServiceError,
    get_max_upload_base64_length,
    list_models,
    transcribe_base64,
    transcribe_file,
)


class TranscribeBase64Request(BaseModel):
    audio_base64: str = Field(
        ...,
        max_length=get_max_upload_base64_length(),
        description="Raw audio file bytes encoded as standard base64.",
    )
    filename: str = Field(..., description="Original audio filename, used for the temporary file suffix.")
    model_id: str | None = Field(None, description="Whisper model id from /api/models. Omit to use models.json default.")
    language: str | None = Field(None, description="Optional language code such as ja, en, zh, or ko.")


app = FastAPI(
    title="Whisper Transcription Server",
    version="1.0.0",
    description=(
        "No-auth Whisper transcription API intended to be placed behind ALB or "
        "Amazon Bedrock AgentCore Gateway. Authentication must be enforced upstream."
    ),
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
def api_models() -> dict[str, object]:
    return list_models()


@app.post("/api/transcriptions")
def api_transcriptions(
    file: UploadFile = File(..., description="Audio file to transcribe."),
    model_id: str | None = Form(None),
    language: str | None = Form(None),
) -> dict[str, object]:
    try:
        return transcribe_file(file.file, filename=file.filename or "", model_id=model_id, language=language)
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.post("/api/transcriptions/base64")
def api_transcriptions_base64(request: TranscribeBase64Request) -> dict[str, object]:
    try:
        return transcribe_base64(
            audio_base64=request.audio_base64,
            filename=request.filename,
            model_id=request.model_id,
            language=request.language,
        )
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
