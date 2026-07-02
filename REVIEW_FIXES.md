# コードレビュー修正指示

対象: `whisper_server` パッケージ(Whisper 文字起こしサーバー)
前提: 2026-07-02 実施のコードレビューで検出した問題の修正指示。優先度順に上から着手すること。

## 共通ルール

- FastAPI + MCP サーバーは正式な仕様である。削除・縮小しない。
- 「default が無効なら API はエラー(フォールバックしない)」という現仕様は維持する(README・テストに明文化済み)。
- 各修正はテストファーストで進め、既存テスト(現在18件)を常に全件パスさせること。
- 修正ごとに conventional commits 形式でコミットを分けること。

---

## 1. [CRITICAL] 共有モデルインスタンスの並行推論を直列化する

**場所**: `whisper_server/service.py` の `_cached_load_model`(lru_cache)、`whisper_server/ui.py` の `cached_load_model`(st.cache_resource)

**問題**:
- openai-whisper の `model.transcribe()` は decoding 中に共有 decoder モジュールへ KV キャッシュ用 forward hook を着脱する。FastAPI の sync エンドポイントはスレッドプールで並列実行されるため、同一モデルへの同時リクエストで hook が競合し、誤転写・クラッシュが起こり得る。
- `functools.lru_cache` はキャッシュミス時の呼び出し自体を排他しないため、同一モデルの初回同時アクセスで数 GB のチェックポイントが多重ロードされ OOM リスクがある。

**修正内容**:
- `lru_cache` をやめ、モデルパスをキーとする自前キャッシュに置き換える。エントリごとに `threading.Lock` を持たせる:
  - ロード時: パスごとのロックを保持した状態でキャッシュを再確認してからロードする(double-checked locking)。
  - 推論時: `model.transcribe()` の呼び出しを、そのモデルのロックを保持して行う(モデル単位で直列化)。
- `ui.py` の `cached_load_model` も廃止し、UI からも service 層の同じキャッシュ・ロック機構を使うよう統一する(実装を一本化する)。
- キャッシュ上限は現行どおり4モデル相当とし、超過時は最も古いものを解放する。

**受け入れ基準**:
- モックモデル(`transcribe` が呼び出し中フラグを立て、並行呼び出しを検出したら失敗するダミー)を使い、複数スレッドから同時に `transcribe_file` を呼んでも競合しないことを検証するテストを追加。
- モックの `load_model` を使い、同一パスへの同時初回アクセスでロードが1回しか走らないことを検証するテストを追加。

## 2. [HIGH] アップロードサイズ上限を設ける

**場所**: `whisper_server/service.py` の `transcribe_file` / `transcribe_base64`、`whisper_server/api.py` の `TranscribeBase64Request`

**問題**:
- multipart 受信は無制限に一時ファイルへ書き込まれるため、巨大リクエストでコンテナのディスクを埋められる。
- `base64.b64decode` はデコード結果全体をメモリへ展開する上、`audio_base64` フィールドに `max_length` が無いため、メモリを無制限に消費させられる。

**修正内容**:
- 環境変数 `WHISPER_MAX_UPLOAD_MB`(デフォルト 200)を追加する。
- `transcribe_file`: チャンク書き込み時にバイト数を加算し、上限超過時点で書き込みを打ち切り `ServiceError(..., status_code=413)` を送出する。
- `TranscribeBase64Request.audio_base64` に `max_length`(上限バイト数 × 4/3 + 余裕)を設定する。デコード後サイズも上限チェックする。
- README に上限と環境変数を追記する。

**受け入れ基準**: 上限超過の multipart / base64 がそれぞれ 413 になるテストを追加。

## 3. [HIGH] 同時 transcribe 数の制限を追加する

**場所**: `whisper_server/service.py`

**問題**: transcribe は CPU バウンドで数分かかり得るが同時実行数の制限が無く、少数の同時リクエストで Starlette のスレッドプール(約40)が枯渇し `/health` まで応答不能になる。

**修正内容**:
- 環境変数 `WHISPER_MAX_CONCURRENCY`(デフォルト 2)と `WHISPER_QUEUE_TIMEOUT_SEC`(デフォルト 30)を追加する。
- `threading.BoundedSemaphore` で transcribe 実行(モデルロード+推論)を制限し、タイムアウト内に取得できなければ `ServiceError("server is busy", status_code=503)` を返す。
- 1 の実装(モデル単位ロック)の外側にかける。

**受け入れ基準**: セマフォ取得タイムアウトで 503 が返るテストを追加(モックで検証、実モデル不要)。

## 4. [MEDIUM] service 層にロギングとエラー変換を追加する

**場所**: `whisper_server/service.py`

**問題**: whisper / ffmpeg の例外(壊れた音声、ffmpeg 失敗など)が素通しで FastAPI のデフォルト 500 になり、`ui.py` と異なりアプリレベルのログが一切残らない。

**修正内容**:
- モジュールレベルで `LOGGER = logging.getLogger(__name__)` を定義する。
- `transcribe_file` 内の推論部分を `try/except Exception` で囲み、`LOGGER.exception(...)` で詳細を記録した上で、汎用メッセージの `ServiceError("transcription failed", status_code=500)` に変換して再送出する(内部例外の詳細をレスポンスに含めない)。
- `ServiceError` はそのまま透過させる(二重ラップしない)。

**受け入れ基準**: モックモデルが例外を投げたとき 500 の `ServiceError` になり、レスポンスに元例外のメッセージが漏れないことのテストを追加。

## 5. [MEDIUM] UI のモデル選択をラベル依存にしない

**場所**: `whisper_server/ui.py` の `_render_model_selector`

**問題**: `labels.index(selected_label)` はラベルが重複した場合に常に先頭のモデルを返す。registry は `id` の重複しか検証していないため、ラベル重複は普通に起こり得る。

**修正内容**: `st.selectbox` に `ModelEntry` のリストをそのまま渡し、`format_func=lambda e: e.label` で表示する(index 検索を廃止)。

## 6. [MEDIUM] リネーム残骸のクリーンアップ

**修正内容**:
- 旧 `app/` ディレクトリ(`__pycache__` のみ残存)を削除する。
- `PLAN.md` のディレクトリ構成・モジュール名を現状(`whisper_server/`、api.py / mcp_server.py / service.py / ui.py、root の requirements.txt)に合わせて更新する。FastAPI + MCP が正式仕様になったことも追記する。
- リポジトリ直下に `.gitignore` を追加する: `__pycache__/`、`*.pyc`、`.pytest_cache/`、`.venv/`。

## 7. [LOW] 細かい堅牢化

1. **base64 の空白許容** (`service.py`): `b64decode` の前に `"".join(audio_base64.split())` で空白・改行を除去する(`base64` CLI の折り返し出力対策)。
2. **シンボリックリンク対策** (`model_registry.py` の `_resolve_model_file`): `resolve()` 後に `model_path.is_relative_to(models_dir)` を検証し、外を指す場合は `ValueError` にする。テストも追加。
3. **README 追記**: 稼働中に `.pt` を差し替えてもキャッシュ済みモデルは入れ替わらないため、モデル差し替え時はコンテナ再起動が必要である旨を明記する。

## 8. [LOW] テストカバレッジの拡充

以下を追加する(実モデル・ネットワークは使わず、`load_registry` やモデルロードは monkeypatch する):

- `tests/test_api.py`: FastAPI `TestClient` で
  - `/health` が 200
  - `/api/models` のスキーマ
  - `ServiceError` → HTTPException のステータスマッピング(400 / 404 / 413 / 503)
  - filename 未指定で 400
- `tests/test_service.py` 拡充: `_select_model` の分岐
  - 有効モデルゼロ → 503
  - default 未設定で model_id 省略 → 503
  - 未知の model_id → 404
  - 明示 model_id の正常系

---

## 完了条件

- `python -m pytest` 全件パス(既存18件 + 追加分)。
- `docker compose build` が成功する。
- README が新しい環境変数(`WHISPER_MAX_UPLOAD_MB`、`WHISPER_MAX_CONCURRENCY`、`WHISPER_QUEUE_TIMEOUT_SEC`)を説明している。
