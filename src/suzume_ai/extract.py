"""動画からすずめを検出・トラッキングし、ピクセル単位で切り抜いて個体ごとに保存する。

1. YOLO (COCO の bird クラス) で検出し、ByteTrack で個体を追跡して ID を付ける
2. 画像を保存するフレームでは、検出枠をプロンプトに軽量 SAM (既定: MobileSAM) で
   セグメンテーションし、すずめ以外の画素を背景色 (既定: 緑 0,255,0) で塗りつぶす
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}

# COCO データセットの "bird" クラス ID
COCO_BIRD_CLASS = 14


@dataclass
class ExtractConfig:
    model: str = "models/yolo11m.pt"
    sam_model: str = "models/mobile_sam.pt"
    conf: float = 0.1
    imgsz: int = 640
    tracker: str = "bytetrack.yaml"
    frame_step: int = 1
    save_every: int = 1
    padding: float = 0.1
    min_size: int = 32
    background: tuple[int, int, int] = (0, 255, 0)  # RGB
    jpeg_quality: int = 95
    device: str = "auto"
    resume: bool = False

DONE_FILE = ".extract_done.txt"


def resolve_device(device: str) -> str:
    """"auto" のときは GPU (CUDA) があれば使い、無ければ CPU にする。"""
    if device != "auto":
        return device
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def find_videos(input_path: Path, recursive: bool) -> list[Path]:
    """入力パス(ファイル or ディレクトリ)から動画ファイル一覧を得る。拡張子は大文字小文字を区別しない。"""
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"入力が見つかりません: {input_path}")
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in input_path.glob(pattern) if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def _padded_box(xyxy, padding: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    pw, ph = (x2 - x1) * padding, (y2 - y1) * padding
    return (
        max(0, int(x1 - pw)),
        max(0, int(y1 - ph)),
        min(w, int(x2 + pw) + 1),
        min(h, int(y2 + ph) + 1),
    )


def segment_crop(frame: np.ndarray, mask: np.ndarray, xyxy, padding: float, bg_bgr) -> np.ndarray:
    """検出枠 (+padding) で切り出し、マスク外の画素を背景色で塗りつぶす。"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _padded_box(xyxy, padding, w, h)
    crop = np.empty((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    crop[:] = bg_bgr
    m = mask[y1:y2, x1:x2]
    crop[m] = frame[y1:y2, x1:x2][m]
    return crop


def _segment(sam, frame: np.ndarray, boxes: list[list[float]], device: str) -> np.ndarray | None:
    """検出枠をプロンプトに SAM でマスクを得る。戻り値は (N, H, W) の bool 配列。"""
    res = sam(frame, bboxes=np.asarray(boxes), device=device, verbose=False)[0]
    if res.masks is None:
        return None
    masks = res.masks.data.cpu().numpy().astype(bool)
    if masks.shape[1:] != frame.shape[:2]:
        masks = np.stack([
            cv2.resize(m.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
            for m in masks
        ])
    return masks


def extract_video(model, sam, video: Path, out_dir: Path, cfg: ExtractConfig) -> tuple[int, int]:
    """1本の動画を処理する。戻り値は (保存した画像数, 検出した個体数)。"""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        logger.error("動画を開けません: %s", video)
        return 0, 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    bg_bgr = cfg.background[::-1]
    track_ids: set[int] = set()
    saved = 0
    first = True
    frame_idx = -1

    with tqdm(total=total, desc=video.name, unit="f", leave=False) as bar:
        while True:
            # frame_step でフレームを間引く (grab はデコードしないので高速)
            if not cap.grab():
                break
            frame_idx += 1
            bar.update(1)
            if frame_idx % cfg.frame_step != 0:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break

            # 動画ごとにトラッカーをリセットするため、最初のフレームだけ persist=False
            results = model.track(
                frame,
                persist=not first,
                tracker=cfg.tracker,
                classes=[COCO_BIRD_CLASS],
                conf=cfg.conf,
                imgsz=cfg.imgsz,
                device=cfg.device,
                half=cfg.device != "cpu",
                verbose=False,
            )
            first = False

            boxes = results[0].boxes
            if boxes is None or boxes.id is None:
                continue
            dets = [
                (xyxy, int(tid))
                for xyxy, tid in zip(boxes.xyxy.tolist(), boxes.id.tolist())
            ]
            track_ids.update(tid for _, tid in dets)

            # 保存しないフレームではトラッキングのみ (SAM は重いので保存時だけ実行)
            if frame_idx % cfg.save_every != 0:
                continue
            dets = [
                (xyxy, tid) for xyxy, tid in dets
                if min(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) >= cfg.min_size
            ]
            if not dets:
                continue

            masks = _segment(sam, frame, [xyxy for xyxy, _ in dets], cfg.device)
            if masks is None:
                continue
            for (xyxy, tid), mask in zip(dets, masks):
                if not mask.any():
                    continue
                crop = segment_crop(frame, mask, xyxy, cfg.padding, bg_bgr)
                name = f"{stem}_{frame_idx:05d}_{tid:03d}.jpg"
                cv2.imwrite(
                    str(out_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality]
                )
                saved += 1

    cap.release()
    return saved, len(track_ids)


def run_extract(input_path: Path, output: Path, recursive: bool, cfg: ExtractConfig) -> None:
    from ultralytics import SAM, YOLO

    videos = find_videos(input_path, recursive)
    if not videos:
        logger.warning("動画ファイルが見つかりません: %s", input_path)
        return
    cfg.device = resolve_device(cfg.device)
    logger.info("%d 本の動画を処理します (device=%s)", len(videos), cfg.device)

    base = input_path if input_path.is_dir() else input_path.parent
    output.mkdir(parents=True, exist_ok=True)
    # 処理済み動画の一覧。Colab の切断などで中断しても --resume で続きから再開できる
    done_path = output / DONE_FILE
    done = set(done_path.read_text().splitlines()) if done_path.exists() else set()

    model = YOLO(cfg.model)
    sam = SAM(cfg.sam_model)

    for i, video in enumerate(videos, 1):
        rel = video.relative_to(base).as_posix()
        if cfg.resume and rel in done:
            logger.info("[%d/%d] %s: 処理済みのためスキップ", i, len(videos), video.name)
            continue
        # 再帰探索時のファイル名衝突を避けるため、入力のサブディレクトリ構成を出力側に再現する
        out_dir = output / video.parent.relative_to(base)
        saved, n_ids = extract_video(model, sam, video, out_dir, cfg)
        with done_path.open("a") as f:
            f.write(rel + "\n")
        if n_ids:
            logger.info("[%d/%d] %s: 個体 %d, 画像 %d 枚", i, len(videos), video.name, n_ids, saved)
        else:
            logger.info("[%d/%d] %s: すずめなし", i, len(videos), video.name)
