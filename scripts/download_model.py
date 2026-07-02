from __future__ import annotations

import argparse
import sys
from pathlib import Path

import whisper


def main() -> int:
    parser = argparse.ArgumentParser(description="Download an official Whisper model into /models.")
    parser.add_argument("model", help="Official Whisper model name, e.g. tiny, small, turbo, large-v3-turbo")
    parser.add_argument("--models-dir", default="/models", help="Directory mounted from the host models/ folder")
    args = parser.parse_args()

    available = set(whisper.available_models())
    if args.model not in available:
        print(f"Unknown model: {args.model}", file=sys.stderr)
        print("Available models:", ", ".join(sorted(available)), file=sys.stderr)
        return 2

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    url = whisper._MODELS[args.model]  # noqa: SLF001 - openai-whisper exposes no public download-only API.
    downloaded = whisper._download(url, root=str(models_dir), in_memory=False)  # noqa: SLF001
    downloaded_path = Path(downloaded)
    print(f"Downloaded: {downloaded_path}")

    config_path = models_dir / "models.json"
    if config_path.exists():
        print(f"models.json exists: {config_path}")
        print("If this model is not selectable in the UI, add an entry like:")
    else:
        print(f"models.json does not exist: {config_path}")
        print("Create models.json with an entry like:")

    print(
        "{\n"
        f'  "id": "{args.model}",\n'
        f'  "label": "{args.model}",\n'
        f'  "file": "{downloaded_path.name}"\n'
        "}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
