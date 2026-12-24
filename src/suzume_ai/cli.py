"""suzume-ai コマンドラインインターフェース。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .extract import DONE_FILE, ExtractConfig, run_extract


def _rgb(value: str) -> tuple[int, int, int]:
    parts = [int(v) for v in value.split(",")]
    if len(parts) != 3 or not all(0 <= v <= 255 for v in parts):
        raise argparse.ArgumentTypeError("R,G,B 形式 (各 0-255) で指定してください")
    return tuple(parts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="suzume-ai", description="すずめ観察動画の解析ツール")
    sub = parser.add_subparsers(dest="command", required=True)

    d = ExtractConfig()
    p = sub.add_parser("extract", help="動画からすずめを個体ごとに抽出して画像出力する")
    p.add_argument("--input", required=True, type=Path, help="入力動画ファイル or ディレクトリ")
    p.add_argument("--output", required=True, type=Path, help="出力ディレクトリ")
    p.add_argument("--recursive", action="store_true", help="入力ディレクトリ以下を再帰的に探索する")
    p.add_argument("--model", default=d.model, help=f"検出用 YOLO モデル (既定: {d.model})")
    p.add_argument("--sam-model", default=d.sam_model,
                   help=f"セグメンテーション用 SAM モデル。models/sam2.1_t.pt なども可 (既定: {d.sam_model})")
    p.add_argument("--conf", type=float, default=d.conf, help=f"検出の信頼度しきい値 (既定: {d.conf})")
    p.add_argument("--imgsz", type=int, default=d.imgsz, help=f"YOLO 推論時の画像サイズ (既定: {d.imgsz})")
    p.add_argument("--tracker", default=d.tracker, help=f"トラッカー設定 (既定: {d.tracker})")
    p.add_argument("--frame-step", type=int, default=d.frame_step,
                   help="N フレームごとに処理する (既定: 1 = 全フレーム)")
    p.add_argument("--save-every", type=int, default=d.save_every,
                   help="N フレームごとに画像を保存する。SAM はこのフレームだけ実行し、"
                        "トラッキングは --frame-step 毎に継続 (既定: 1)")
    p.add_argument("--padding", type=float, default=d.padding,
                   help=f"切り出し時に枠を広げる割合 (既定: {d.padding})")
    p.add_argument("--min-size", type=int, default=d.min_size,
                   help=f"この画素数より小さい検出は保存しない (既定: {d.min_size})")
    p.add_argument("--background", type=_rgb, default=d.background,
                   help="背景 (すずめ以外) の塗りつぶし色 R,G,B (既定: 0,255,0)")
    p.add_argument("--device", default=d.device,
                   help="推論デバイス。auto は GPU があれば使う (例: auto, cpu, cuda:0。既定: auto)")
    p.add_argument("--resume", action="store_true",
                   help=f"出力先の {DONE_FILE} に記録された処理済み動画をスキップする")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "extract":
        cfg = ExtractConfig(
            model=args.model,
            sam_model=args.sam_model,
            conf=args.conf,
            imgsz=args.imgsz,
            tracker=args.tracker,
            frame_step=max(1, args.frame_step),
            save_every=max(1, args.save_every),
            padding=args.padding,
            min_size=args.min_size,
            background=args.background,
            device=args.device,
            resume=args.resume,
        )
        run_extract(args.input, args.output, args.recursive, cfg)
