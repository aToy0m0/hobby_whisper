from __future__ import annotations

import logging
import os
from pathlib import Path

import streamlit as st

from whisper_server.model_registry import ModelEntry, load_registry
from whisper_server.service import ServiceError, transcribe_file


LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = ("mp3", "wav", "m4a", "ogg", "flac")
LANGUAGE_OPTIONS = {
    "自動検出": None,
    "日本語": "ja",
    "英語": "en",
    "中国語": "zh",
    "韓国語": "ko",
}


def main() -> None:
    st.set_page_config(page_title="Whisper 文字起こし", page_icon="🎙️", layout="wide")
    st.title("Whisper 文字起こし")

    models_dir = Path(os.environ.get("WHISPER_MODELS_DIR", "/models"))
    config_path = Path(os.environ.get("WHISPER_MODELS_CONFIG", str(models_dir / "models.json")))
    registry = load_registry(config_path=config_path, models_dir=models_dir)

    for warning in registry.warnings:
        LOGGER.warning("Model registry warning: %s", warning)

    if not registry.models:
        st.error("利用できるモデルがありません。詳細はサーバーログを確認してください。")
        st.stop()

    with st.sidebar:
        selected_entry = _render_model_selector(registry.models, registry.default_id)
        language_label = st.selectbox("言語", list(LANGUAGE_OPTIONS.keys()), index=0)
        language = LANGUAGE_OPTIONS[language_label]

    uploaded = st.file_uploader(
        "音声ファイル",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=False,
    )
    if uploaded is None:
        st.info("mp3 / wav / m4a / ogg / flac の音声ファイルをアップロードしてください。")
    else:
        st.audio(uploaded)
        if st.button("文字起こし開始", type="primary"):
            try:
                with st.spinner("文字起こし中..."):
                    uploaded.seek(0)
                    result = transcribe_file(
                        uploaded,
                        filename=uploaded.name,
                        model_id=selected_entry.id,
                        language=language,
                    )
                st.session_state["last_transcription"] = {
                    "text": str(result["text"]),
                    "timestamped_text": str(result["timestamped_text"]),
                    "language": result["language"],
                    "elapsed_sec": float(result["elapsed_sec"]),
                    "source_name": uploaded.name,
                    "model_label": selected_entry.label,
                }
            except ServiceError:
                LOGGER.exception("Transcription failed")
                st.error("文字起こしに失敗しました。詳細はサーバーログを確認してください。")
            except Exception:  # noqa: BLE001 - details go to logs, not UI.
                LOGGER.exception("Transcription failed")
                st.error("文字起こしに失敗しました。詳細はサーバーログを確認してください。")

    last_transcription = st.session_state.get("last_transcription")
    if last_transcription is not None:
        _render_transcription_result(last_transcription)


def _render_transcription_result(result: dict[str, object]) -> None:
    st.subheader("結果")
    elapsed_sec = float(result["elapsed_sec"])
    st.caption(
        f"モデル: {result['model_label']} / "
        f"検出言語: {result['language'] or '不明'} / "
        f"処理時間: {elapsed_sec:.1f} 秒"
    )
    st.text_area("本文", value=str(result["text"]), height=260)

    timestamped_text = str(result["timestamped_text"])
    with st.expander("タイムスタンプ付きセグメント", expanded=True):
        st.text_area("セグメント", value=timestamped_text, height=260)

    col_plain, col_timestamped = st.columns(2)
    with col_plain:
        st.download_button(
            "本文をダウンロード",
            data=str(result["text"]),
            file_name=f"{_download_stem(str(result['source_name']))}.txt",
            mime="text/plain",
        )
    with col_timestamped:
        st.download_button(
            "タイムスタンプ付きをダウンロード",
            data=timestamped_text,
            file_name=f"{_download_stem(str(result['source_name']))}_timestamped.txt",
            mime="text/plain",
        )


def _download_stem(source_name: str) -> str:
    stem = Path(source_name).stem.strip()
    return stem or "transcription"


def _render_model_selector(models: tuple[ModelEntry, ...], default_id: str | None) -> ModelEntry:
    default_index = 0
    if default_id is not None:
        for index, entry in enumerate(models):
            if entry.id == default_id:
                default_index = index
                break

    return st.selectbox("モデル", models, index=default_index, format_func=lambda entry: entry.label)


if __name__ == "__main__":
    main()
