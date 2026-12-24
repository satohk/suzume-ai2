# suzume-ai

すずめ観察動画を解析する CLI ツール。

## セットアップ

PyTorch は実行環境に合わせて extra で選ぶ。

```bash
uv sync --extra cpu    # ローカル (GPU なし): CPU 版 PyTorch
uv sync --extra cuda   # Google Colab など (GPU あり): CUDA 12.6 版 PyTorch
```

`--device` の既定は `auto` で、GPU があれば自動で使う。

### Google Colab で動かす

ランタイムのタイプを GPU にしてから、ターミナルで実行する。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env   # uv が無い場合
git clone https://github.com/satohk/suzume-ai2.git && cd suzume-ai2
uv sync --extra cuda
uv run suzume-ai extract --input /content/drive/MyDrive/suzume2026 --output /content/drive/MyDrive/suzume-ai/extract --resume
```

Drive は事前にノートブックのセルで `from google.colab import drive; drive.mount('/content/drive')` を実行してマウントしておく。
`--resume` を付けると、出力先の `.extract_done.txt` に記録された処理済みの動画を飛ばすので、切断後も同じコマンドで続きから再開できる。

初回実行時に YOLO (`models/yolo11m.pt`) と MobileSAM (`models/mobile_sam.pt`) の重みが自動でダウンロードされる。

## extract: すずめの抽出

1. YOLO (COCO の bird クラス) ですずめを検出し、ByteTrack で個体を追跡して ID を付ける
2. 画像を保存するフレームでは、検出枠をプロンプトに軽量 SAM (既定: MobileSAM) でピクセル単位にセグメンテーションする
3. 個体ごとに切り出し、すずめ以外の画素を背景色 (既定: 緑 `0,255,0`) で塗りつぶして JPEG で保存する

```bash
uv run suzume-ai extract --input input/suzume2026 --output output/extract
uv run suzume-ai extract --input input/suzume2026/DSCF0004.AVI --output output/extract
uv run suzume-ai extract --input input --output output/extract --recursive
```

出力ファイル名: `<入力動画名>_<frame番号>_<個体ID>.jpg` (例: `DSCF0004_00123_002.jpg`)

- frame 番号は動画先頭からの 0 始まりの番号 (5 桁ゼロ埋め)
- 個体 ID は動画ごとに 1 から振り直す (動画をまたいだ同一個体の対応付けはしない)
- `--recursive` 指定時は、入力のサブディレクトリ構成を出力側にも再現する
- すずめが写っていない動画からは何も出力されない

| オプション | 既定値 | 説明 |
|---|---|---|
| `--input` | (必須) | 入力動画ファイル or ディレクトリ |
| `--output` | (必須) | 出力ディレクトリ |
| `--recursive` | off | 入力ディレクトリ以下を再帰的に探索 |
| `--model` | `models/yolo11m.pt` | 検出用 YOLO モデル |
| `--sam-model` | `models/mobile_sam.pt` | セグメンテーション用 SAM。`models/sam2.1_t.pt` も可 (約 2 倍遅い) |
| `--conf` | 0.1 | 検出しきい値。低スコア検出の扱いはトラッカー側で判定 |
| `--imgsz` | 640 | YOLO 推論時の画像サイズ |
| `--tracker` | `bytetrack.yaml` | トラッカー設定 (`botsort.yaml` も可) |
| `--frame-step` | 1 | N フレームごとに処理 (処理時間が 1/N) |
| `--save-every` | 1 | N フレームごとに画像を保存。SAM はこのフレームだけ実行 (トラッキングは継続) |
| `--padding` | 0.1 | 切り出し枠を広げる割合 |
| `--min-size` | 32 | これより小さい (px) 検出は保存しない |
| `--background` | `0,255,0` | 背景の塗りつぶし色 (R,G,B) |
| `--device` | `auto` | 推論デバイス (`auto` / `cpu` / `cuda:0`) |
| `--resume` | off | 処理済みの動画をスキップ |

### 処理時間の目安 (Ryzen 5 3500U, GPU なし, 4K/10fps/600 フレームの動画)

| 設定 | 1 本あたり | 全 348 本 |
|---|---|---|
| 既定 (全フレーム保存) | 約 30 分 | 約 7 日 |
| `--save-every 10` (1 秒に 1 枚) | 約 7.5 分 | 約 2 日 |

時間の大半は SAM によるセグメンテーション (1 フレーム約 2〜3 秒)。
SAM3 も試したが、この CPU では 1 フレーム 40〜100 秒かかるため採用していない。
