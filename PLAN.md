# Whisper 文字起こしツール(Docker版)実装計画

## 背景と目的

参考記事: https://zenn.dev/fumi_mizu/articles/79adf732e48f44 (openai-whisper + Streamlit の文字起こしツール)

上記記事の Web インターフェース版をベースに、REST API / MCP / Streamlit UI を同じ Whisper 処理で提供する Docker サーバーを作る。

### 必須要件

1. **Docker 化**: `docker compose up` だけで FastAPI REST API、MCP Streamable HTTP、Streamlit UI が起動する。
2. **モデルはイメージに含めない**: モデルファイル(.pt)は重いので Docker イメージには焼き込まず、ホスト側のディレクトリをコンテナにボリュームマウントして、そこから直接ロードする。
3. **ホスト側共有フォルダ**: リポジトリ直下に `models/` フォルダを作り、これをコンテナの `/models` にマウントする。中身は:
   - `models.json` — 設定ファイル
   - `*.pt` — ダウンロード済みの Whisper モデルファイル
4. **models.json の役割**: 「置いてあるモデルファイル」と「表示ラベル」の対応付け。API/MCP/UI は models.json の内容から利用可能モデルを動的に生成する(コードにモデル名をハードコードしない)。
5. **API/MCP は正式仕様**: FastAPI と MCP サーバーは UI の補助ではなく正式な利用面として維持する。

### 非要件(やらないこと)

- GPU 対応は必須ではない(CPU 動作を基本とし、GPU は将来拡張としてメモのみ残す)。
- アプリ内認証は不要。ALB や Amazon Bedrock AgentCore Gateway など上流で認証する。
- コマンドライン版(transcribe.py)は不要。

---

## 全体構成

### ディレクトリ構成(ホスト側)

```
37_whisper/
├── PLAN.md                    # 本ファイル
├── README.md                  # セットアップ・使い方
├── docker-compose.yml
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── whisper_server/
│   ├── api.py                 # FastAPI REST API
│   ├── mcp_server.py          # MCP Streamable HTTP サーバー
│   ├── service.py             # API/MCP/UI 共通の文字起こしサービス
│   ├── ui.py                  # Streamlit UI(エントリポイント)
│   ├── model_registry.py      # models.json の読み込み・検証
│   ├── transcriber.py         # Whisper のロードと文字起こし処理
│   └── __init__.py
├── scripts/
│   └── download_model.py      # モデルを models/ にダウンロードするヘルパー
├── models/                    # ★ホスト側共有フォルダ(→ /models にマウント)
│   ├── models.json
│   ├── .gitignore             # *.pt を git 管理外にする
│   └── (large-v3-turbo.pt など、ユーザーがダウンロードして配置)
└── tests/
    ├── test_api.py
    ├── test_model_registry.py
    ├── test_service.py
    └── test_transcriber.py
```

### コンテナ内のパス

| ホスト | コンテナ | 用途 |
|---|---|---|
| `./models/` | `/models` | モデルファイルと models.json |
| (アップロード音声) | `/tmp/...` | Streamlit の一時ファイル。マウント不要 |

アプリコード(`whisper_server/`)はイメージにコピーする(開発時は任意で bind mount してホットリロード可、compose にコメントで記載)。

---

## models.json 仕様

パス: コンテナ内 `/models/models.json`(環境変数 `WHISPER_MODELS_CONFIG` で上書き可能、デフォルト `/models/models.json`)。

```json
{
  "default": "large-v3-turbo",
  "models": [
    {
      "id": "large-v3-turbo",
      "label": "高精度・高速(推奨)",
      "file": "large-v3-turbo.pt"
    },
    {
      "id": "small",
      "label": "軽量・お試し用",
      "file": "small.pt"
    }
  ]
}
```

### フィールド定義

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `default` | string | 任意 | UI/API の既定モデル `id`。無効または省略時はフォールバックせず警告/エラーにする |
| `models[].id` | string | 必須 | 一意な識別子(重複はエラー) |
| `models[].label` | string | 必須 | UI のドロップダウンに表示する文字列 |
| `models[].file` | string | 必須 | `/models` からの相対ファイル名。パス区切りや `..` を含む値は不正として拒否する(ディレクトリトラバーサル防止) |

### 検証ルール(model_registry.py)

読み込み時に以下を検証し、結果を「有効モデル一覧」と「警告一覧」として返す:

1. `models.json` が存在しない/JSON として壊れている → アプリは起動するが、UI にエラーメッセージとセットアップ手順(下記 README 参照)を表示して停止。
2. 必須フィールド欠落・型不正・`id` 重複 → 該当エントリをスキップし、警告として UI に表示。
3. `file` の実体が `/models` に存在しない → 該当エントリを選択不可とし、「ファイルが見つかりません: xxx.pt」と UI に警告表示。
4. 有効なモデルが 1 つもない → エラーメッセージとダウンロード手順を UI に表示。
5. `default` が有効モデルに無い → 警告を出し、API で model_id 省略時はエラーにする(フォールバックしない)。

実装メモ: dataclass(frozen=True)で `ModelEntry(id, label, path)` を定義し、検証済みの新しいオブジェクトを返す(引数の辞書を書き換えない)。

---

## 各コンポーネントの設計

### 1. Dockerfile

- ベース: `python:3.11-slim`
- `apt-get install -y ffmpeg`(openai-whisper の必須依存)
- `requirements.txt` を先にコピーして `pip install`(レイヤーキャッシュ活用)
- `whisper_server/` と `scripts/` をコピー
- 非 root ユーザーで実行
- `EXPOSE 8000 8001 8501`、CMD は `uvicorn whisper_server.api:app --host 0.0.0.0 --port 8000`
- モデルファイルは一切 COPY しない(要件)

### 2. requirements.txt

記事の構成を踏襲しつつ最小限に:

```
openai-whisper>=20231117
torch>=2.0.0
numpy==1.26.4        # NumPy 2.x と torch/whisper の互換性問題回避のため固定(記事より)
streamlit>=1.27.0
```

- torch は CPU 版で十分。イメージサイズ削減のため `--index-url https://download.pytorch.org/whl/cpu` の利用を検討(Dockerfile 内で指定)。
- librosa / pydub / soundfile は whisper 本体が ffmpeg で処理するため原則不要。実装時に不要なら入れない。

### 3. docker-compose.yml

```yaml
services:
  api:
    build: .
    ports:
      - "65000:8000"
    volumes:
      - ./models:/models
    environment:
      - WHISPER_MODELS_DIR=/models
      - WHISPER_MODELS_CONFIG=/models/models.json
      - WHISPER_MAX_UPLOAD_MB=200
      - WHISPER_MAX_CONCURRENCY=2
      - WHISPER_QUEUE_TIMEOUT_SEC=30
    # 開発時ホットリロード用(任意):
    #   - ./whisper_server:/app/whisper_server
```

- `./models` は rw でマウント(download_model.py がここに書き込むため)。アプリ本体は読み取りのみで使う。
- メモリ上限は必要に応じて `deploy.resources` でなくローカル用なので省略可。large 系モデルは RAM を数 GB 使う旨を README に記載。

### 4. whisper_server/model_registry.py

- 責務: models.json の読み込み・スキーマ検証・ファイル存在確認のみ(UI や whisper に依存しない純粋ロジック)。
- 公開 API 案:
  ```python
  @dataclass(frozen=True)
  class ModelEntry:
      id: str
      label: str
      path: Path  # /models/xxx.pt の絶対パス

  @dataclass(frozen=True)
  class Registry:
      models: tuple[ModelEntry, ...]   # 有効モデルのみ
      warnings: tuple[str, ...]        # UI に表示する警告
      default_id: str | None

  def load_registry(config_path: Path, models_dir: Path) -> Registry: ...
  ```
- 例外は投げず Registry で状態を返す方針(UI 側で表示制御しやすい)。ただし config 不在は `Registry(models=(), warnings=("models.json が見つかりません...",), default_id=None)` のように表現。

### 5. whisper_server/transcriber.py

- 責務: モデルのロードと文字起こし。
- `whisper.load_model()` は**モデル名だけでなく .pt ファイルへのパスも受け付ける**ので、`whisper.load_model(str(entry.path), device=device)` でマウント先から直接ロードする(これによりコンテナ内へのダウンロードが発生しない)。
- device は `"cuda" if torch.cuda.is_available() else "cpu"`(実質 CPU)。
- 公開 API 案:
  ```python
  def load_model(entry: ModelEntry) -> whisper.Whisper: ...
  def transcribe(model, audio_path: Path, language: str | None) -> TranscriptionResult: ...
  ```
- `TranscriptionResult` は frozen dataclass で `text`、`segments`(start/end/text)、`language`、`elapsed_sec` を持つ。
- セグメントのタイムスタンプは `HH:MM:SS` に整形するユーティリティを含める。

### 6. whisper_server/ui.py(Streamlit UI)

記事の UI 構成を踏襲:

1. 起動時に `load_registry()` を実行。警告があれば `st.warning`、有効モデルゼロなら `st.error` + セットアップ手順を表示して `st.stop()`。
2. サイドバー:
   - モデル選択: `st.selectbox` — **選択肢は ModelEntry、表示は label、実行時は id**(ラベル重複に依存しない)
   - 言語選択: 自動検出 / 日本語 / 英語 など
3. メイン:
   - ファイルアップロード(mp3 / wav / m4a / ogg / flac)
   - `st.audio` でプレビュー
   - 「文字起こし開始」ボタン → スピナー表示 → 実行
   - 結果: プレーンテキスト表示、タイムスタンプ付きセグメント表示(expander)
   - ダウンロードボタン: `.txt`(本文のみ)と `.txt`(タイムスタンプ付き)の 2 種
4. モデルロードと推論は `service.py` の共通キャッシュ/ロック機構を使う。
5. アップロードファイルは service 層で一時ファイルに書き出して whisper に渡し、処理後に削除(try/finally)。
6. エラーハンドリング: 文字起こし失敗時は `st.error` でユーザー向けメッセージ + 例外詳細は logger へ。

### 7. scripts/download_model.py

ホストにモデルを用意するためのヘルパー。コンテナ経由で実行する想定:

```bash
docker compose run --rm api python scripts/download_model.py large-v3-turbo
```

- 引数: openai-whisper の公式モデル名(tiny / base / small / medium / large-v3 / large-v3-turbo(turbo) など)。`whisper.available_models()` を選択肢として表示。
- 動作: `whisper._download(whisper._MODELS[name], root="/models", in_memory=False)` 相当でチェックサム検証付きダウンロードを `/models`(= ホストの `./models/`)に保存。モデル全体を RAM にロードしないこと(load_model は使わない)。
- ダウンロード後、`models.json` に該当 `id` のエントリが無ければ「models.json に以下を追記してください」というスニペットを標準出力に表示する(**自動で JSON は書き換えない** — ユーザーがラベルを自分で決める運用のため)。
- 手動配置も可: ユーザーが既存の .pt を `models/` に置いて models.json に追記するだけでも動く。

### 8. models/ の初期状態

- `models/models.json` はリポジトリにコミットする(上記サンプル内容。ファイル未配置ならUIに警告が出るだけで壊れない)。
- `models/.gitignore` に `*.pt` を記載。

### 9. README.md

以下を記載:
- 前提: Docker Desktop
- セットアップ手順: ① `docker compose build` → ② `download_model.py` でモデル取得(または手動配置) → ③ models.json のラベル編集 → ④ `docker compose up` → ⑤ API `http://localhost:65000` / MCP `http://localhost:65001/mcp` / UI `http://localhost:65002`
- models.json の書式説明(上記仕様の要約)
- モデル別のおおよそのサイズ・必要メモリの目安表
- トラブルシューティング: モデルが見つからない / メモリ不足 / NumPy バージョン問題

---

## テスト計画

pytest を dev 依存として `tests/` に配置(コンテナ外・ホストの venv でも、`docker compose run` でも実行可能にする)。

1. **test_model_registry.py**(最重要・純粋ロジックなので網羅的に):
   - 正常系: 有効な JSON + 実在ファイル → models / default が正しい
   - models.json 不在 / 壊れた JSON / 必須フィールド欠落 / id 重複
   - file 実体なし → warnings に入り models から除外
   - `file` に `../` やパス区切りを含む → 拒否
   - default が無効 → フォールバックせず警告
   - tmp_path フィクスチャで実ファイルを使う(モック不要)
2. **transcriber のユーティリティ**: タイムスタンプ整形(`format_timestamp`)の境界値テスト。whisper 本体の呼び出しはモック化し、実モデルを使うテストは書かない(重いため)。
3. UI(ui.py)は手動確認とする。確認チェックリストを README か PR 説明に記載:
   - [ ] models.json のラベルがドロップダウンに表示される
   - [ ] .pt が無いエントリで警告が出る
   - [ ] 短い音声(数十秒)の mp3 / wav で文字起こしが完了する
   - [ ] txt / タイムスタンプ付き txt がダウンロードできる
   - [ ] モデル切り替えで再ロードされる

---

## 実装フェーズ(Codex への指示単位)

### Phase 1: 骨組み
- ディレクトリ構成、Dockerfile、docker-compose.yml、requirements.txt、models/models.json(サンプル)、models/.gitignore、.dockerignore
- 受け入れ基準: `docker compose build` が成功する

### Phase 2: model_registry + テスト
- `whisper_server/model_registry.py` と `tests/test_model_registry.py` を実装(テストファースト)
- 受け入れ基準: `pytest` 全件パス

### Phase 3: transcriber + ui.py
- `whisper_server/transcriber.py`、`whisper_server/ui.py` を実装
- 受け入れ基準: `docker compose up` で UI が表示され、モデル未配置時に案内メッセージが出る

### Phase 4: download_model.py + README
- ダウンロードスクリプトと README を作成
- 受け入れ基準: `docker compose run --rm api python scripts/download_model.py tiny` で `models/tiny.pt` がホスト側に生成され、models.json に追記後、UI から tiny で文字起こしできる(手動 E2E)

### 将来拡張メモ(今回はやらない)
- GPU 対応: compose に `nvidia` ランタイム設定 + torch CUDA 版のプロファイル追加
- faster-whisper への差し替え(models.json に `engine` フィールドを足せば共存可能な設計にしてある)
- SRT / VTT 形式でのエクスポート

---

## 主要な設計判断の根拠

| 判断 | 根拠 |
|---|---|
| `whisper.load_model()` にパスを直接渡す | イメージ・コンテナ内にモデルを持たない要件を最も単純に満たす。openai-whisper は公式にチェックポイントパスのロードをサポート |
| models.json を手書き運用(スクリプトで自動編集しない) | 「ラベルはユーザーが決める」という利用目的に合致。設定破壊のリスクも避けられる |
| registry を例外でなく warnings で返す | モデル 1 個が壊れていても他のモデルで UI を使い続けられる |
| NumPy 1.26.4 固定 | 記事で報告されている torch/whisper との互換性問題の回避 |
| Streamlit 継続採用 | 記事のコードを最大限流用でき、個人利用の要件に十分 |
