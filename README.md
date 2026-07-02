# Whisper 文字起こし Docker/API/MCP サーバー

openai-whisper を使った文字起こしサーバーです。REST API、MCP、Streamlit UI を同じ Docker イメージから起動できます。モデルファイルは Docker イメージに含めず、ホスト側の `models/` をコンテナの `/models` にマウントして読み込みます。

アプリ内認証は実装していません。ALB、Amazon Bedrock AgentCore Gateway、API Gateway、Cognito など上流で認証・認可を強制してください。

## 前提

- Docker Desktop
- 数 GB 以上の空きディスク
- large/turbo 系モデルを使う場合は十分な RAM

## セットアップ

```bash
docker compose build
docker compose run --rm api python scripts/download_model.py small
docker compose run --rm api python scripts/download_model.py tiny
docker compose up
```

起動後、次のエンドポイントを使えます。

- REST API: `http://localhost:65000`
- OpenAPI: `http://localhost:65000/openapi.json`
- Swagger UI: `http://localhost:65000/docs`
- MCP Streamable HTTP: `http://localhost:65001/mcp`
- Streamlit UI: `http://localhost:65002`

初期状態の `models/models.json` は `small.pt` を default として、`large-v3-turbo.pt`、`small.pt`、`tiny.pt` を参照します。参照先の `.pt` が存在しないモデルは使えません。

```json
{
  "default": "small",
  "models": [
    {
      "id": "large-v3-turbo",
      "label": "高精度・高速（推奨）",
      "file": "large-v3-turbo.pt"
    },
    {
      "id": "small",
      "label": "軽量・試用向け",
      "file": "small.pt"
    },
    {
      "id": "tiny",
      "label": "最小・動作確認向け",
      "file": "tiny.pt"
    }
  ]
}
```

`models.json` は自動編集しません。表示ラベルは利用者が決める前提です。

モデルはプロセス内にキャッシュされます。稼働中に `.pt` を差し替えても読み込み済みモデルは入れ替わらないため、モデルファイルを差し替えた場合はコンテナを再起動してください。

## models.json

```json
{
  "default": "small",
  "models": [
    {
      "id": "small",
      "label": "軽量・試用向け",
      "file": "small.pt"
    }
  ]
}
```

- `default`: 初期選択したい `id`
- `models[].id`: 一意な識別子
- `models[].label`: UI の表示名
- `models[].file`: `models/` 直下の `.pt` ファイル名

`file` に絶対パス、`../`、サブディレクトリは指定できません。該当 `.pt` が存在しないエントリは UI で選択できず、警告として表示されます。有効なモデルが 1 件もなければ UI は停止します。

## モデル目安

| モデル | 目安 |
|---|---|
| tiny/base | 動作確認向け |
| small | 軽めの実用向け |
| medium | 精度重視、メモリ消費大 |
| large-v3 / large-v3-turbo / turbo | 高精度、数 GB 以上のメモリが必要 |

openai-whisper 公式では `turbo` と `large-v3-turbo` の両方がモデル名として提供されています。

## 使い方

1. `models/` に `.pt` ファイルを配置します。
2. `models/models.json` にモデルの `id`、`label`、`file` を記載します。
3. `docker compose up` で起動します。
4. REST API、MCP、UI のいずれかから文字起こしします。

## REST API

ヘルスチェック:

```bash
curl http://localhost:65000/health
```

モデル一覧:

```bash
curl http://localhost:65000/api/models
```

multipart で音声ファイルを送る:

```bash
curl -X POST http://localhost:65000/api/transcriptions \
  -F "file=@sample.wav" \
  -F "model_id=small" \
  -F "language=ja"
```

AgentCore Gateway の OpenAPI target など、multipart を扱いづらい経路では base64 JSON を使えます。

```bash
curl -X POST http://localhost:65000/api/transcriptions/base64 \
  -H "Content-Type: application/json" \
  -d '{"audio_base64":"...","filename":"sample.wav","model_id":"small","language":"ja"}'
```

`model_id` を省略した場合は `models/models.json` の `default` を使います。`default` が不正または未設定なら、別モデルには逃がさずエラーを返します。

## 環境変数

| 変数 | デフォルト | 説明 |
|---|---:|---|
| `WHISPER_MODELS_DIR` | `/models` | モデルファイル配置ディレクトリ |
| `WHISPER_MODELS_CONFIG` | `/models/models.json` | モデル定義JSON |
| `WHISPER_MAX_UPLOAD_MB` | `200` | multipart / base64 の最大音声サイズ。超過時は 413 |
| `WHISPER_MAX_CONCURRENCY` | `2` | モデルロードと文字起こしの同時実行上限 |
| `WHISPER_QUEUE_TIMEOUT_SEC` | `30` | 同時実行枠が空くまで待つ秒数。超過時は 503 |

同一モデルへの推論はモデル単位で直列化します。openai-whisper の内部状態競合を避けるためです。

## MCP

MCP は Streamable HTTP で `http://localhost:65001/mcp` に公開します。

提供ツール:

- `list_whisper_models`: 設定済みモデルと警告を返します。
- `transcribe_audio_base64`: base64 エンコードした音声を文字起こしします。

## トラブルシュート

- モデルが見つからない: `models/models.json` の `file` と `models/` 内の実ファイル名を確認してください。
- モデルを差し替えた: キャッシュ済みモデルは自動更新されないため、コンテナを再起動してください。
- JSON エラー: `models/models.json` が正しい JSON か確認してください。
- メモリ不足: 小さいモデルを使ってください。
- NumPy/Torch 周辺の互換性問題: この Docker 構成では `numpy==1.26.4` に固定しています。

## テスト

ホスト側に pytest がある場合:

```bash
python -m pytest
```

コンテナ内で実行する場合:

```bash
docker compose run --rm api python -m pip install pytest
docker compose run --rm api python -m pytest
```

## ライセンス / 謝辞

このリポジトリのライセンスは未指定です。公開時に利用条件を明確にする場合は、別途 `LICENSE` ファイルを追加してください。

本プロジェクトの初期構想と Streamlit UI の基本方針は、Zenn 記事「[ローカルで無料で使える！OpenAI Whisperによる文字起こしツールの構築方法](https://zenn.dev/fumi_mizu/articles/79adf732e48f44#web%E3%82%A4%E3%83%B3%E3%82%BF%E3%83%BC%E3%83%95%E3%82%A7%E3%83%BC%E3%82%B9%E7%89%88%E3%81%AE%E5%AE%9F%E8%A1%8C)」(ふみぺん@CursorAI研究所) を参考にしました。記事公開に感謝します。
