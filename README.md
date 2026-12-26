# suzume-ai

すずめ観察動画を解析する CLI ツール。

## セットアップ

PyTorch は実行環境に合わせて extra で選ぶ。

```bash
uv sync --extra cpu    # ローカル (GPU なし): CPU 版 PyTorch
uv sync --extra cuda   # Google Colab など (GPU あり): CUDA 12.6 版 PyTorch
```

`--device` の既定は `auto` で、GPU があれば自動で使う。SAM3 は重いので GPU での実行が前提 (CPU では 1 フレーム 1 分前後かかる)。

### Google Colab で動かす

ランタイムのタイプを GPU にしてから、ターミナルで実行する。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env   # uv が無い場合
git clone https://github.com/satohk/suzume-ai2.git && cd suzume-ai2
uv sync --extra cuda
export HF_TOKEN=hf_xxx   # SAM3 の重みを自動ダウンロードする場合
uv run suzume-ai extract --input /content/drive/MyDrive/suzume2026 --output /content/drive/MyDrive/suzume-ai/extract --resume
```

Drive は事前にノートブックのセルで `from google.colab import drive; drive.mount('/content/drive')` を実行してマウントしておく。
`--resume` を付けると、切断後も同じコマンドで続きのフレームから再開できる ([詳細](#中断と再開))。

### SAM3 の重みファイル

SAM3 の重み (`sam3.pt`, 約 3.4GB) は利用申請が必要。

1. https://huggingface.co/facebook/sam3 で利用規約に同意してアクセス申請し、承認を受ける
2. 次のどちらかで用意する
   - 環境変数 `HF_TOKEN` にアクセストークンを設定しておくと、`models/sam3.pt` が無いとき初回実行時に自動でダウンロードされる
   - 手動でダウンロードして `models/sam3.pt` に置く (別の場所なら `--model` で指定。例: Drive 上に置いて毎回のダウンロードを省く)

## extract: すずめの抽出

1. SAM3 にテキストプロンプト (既定 `sparrow`) を与え、動画内のすずめをピクセル単位でセグメンテーションする
2. SAM3 の動画トラッカーで個体を追跡し、ID を付ける
3. 個体ごとに切り出し、すずめ以外の画素を背景色 (既定: 緑 `0,255,0`) で塗りつぶして JPEG で保存する

```bash
uv run suzume-ai extract --input input/suzume2026 --output output/extract
uv run suzume-ai extract --input input/suzume2026/DSCF0004.AVI --output output/extract
uv run suzume-ai extract --input input --output output/extract --recursive
```

出力ファイル名: `<入力動画名>_<frame番号>_<個体ID>.jpg` (例: `DSCF0004_00123_002.jpg`)

- frame 番号は動画先頭からの 0 始まりの番号 (5 桁ゼロ埋め)
- 個体 ID は動画ごとに 0 から振り直す (動画をまたいだ同一個体の対応付けはしない)
- `--recursive` 指定時は、入力のサブディレクトリ構成を出力側にも再現する
- すずめが写っていない動画からは何も出力されない

| オプション | 既定値 | 説明 |
|---|---|---|
| `--input` | (必須) | 入力動画ファイル or ディレクトリ |
| `--output` | (必須) | 出力ディレクトリ |
| `--recursive` | off | 入力ディレクトリ以下を再帰的に探索 |
| `--model` | `models/sam3.pt` | SAM3 の重みファイル |
| `--prompt` | `sparrow` | SAM3 に与えるテキストプロンプト (`bird` なども可) |
| `--conf` | 0.25 | 信頼度しきい値 |
| `--imgsz` | 1008 | 推論時の画像サイズ (14 の倍数)。小さくすると高速 |
| `--frame-step` | 1 | N フレームごとに処理 (処理時間が 1/N) |
| `--save-every` | 1 | N フレームごとに画像を保存 (トラッキングは継続) |
| `--padding` | 0.1 | 切り出し枠を広げる割合 |
| `--min-size` | 32 | これより小さい (px) 検出は保存しない |
| `--background` | `0,255,0` | 背景の塗りつぶし色 (R,G,B) |
| `--device` | `auto` | 推論デバイス (`auto` / `cpu` / `cuda:0`) |
| `--fp32` | off | GPU でも FP16 を使わず FP32 で推論 (FP16 で不具合が出たとき用) |
| `--resume` | off | 中断した続きのフレームから再開 (処理済みの動画はスキップ) |

### 中断と再開

`--resume` を付けると、処理済みの動画 (出力先の `.extract_done.txt` に記録) を飛ばし、途中だった動画は続きのフレームから処理する。

- 途中経過は `--resume` の有無にかかわらず、1 フレームごとに出力先の `.<動画ファイル名>.progress.json` に保存され、その動画が終わると削除される
- 再開時は直前の最大 5 フレームを推論し直し、検出枠の重なりで中断前の個体 ID を引き継ぐ。その間に写っていなかった個体などは対応付けられず、新しい ID になる
- `--prompt` や `--frame-step` など出力に影響する設定を変えた場合は、途中の動画を最初から処理し直す

### 処理時間の目安

- CPU (Ryzen 5 3500U, `--imgsz 644`): 1 フレーム約 40〜110 秒。実用的ではない
- GPU: 未計測
