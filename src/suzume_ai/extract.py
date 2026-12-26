"""動画からすずめを SAM3 でセグメンテーション・トラッキングし、個体ごとに切り抜いて保存する。

SAM3 (Segment Anything Model 3) にテキストプロンプト (既定: "sparrow") を与え、
動画全体で個体を追跡しながらピクセル単位のマスクを得る。
切り出し画像では、マスク外 (すずめ以外) の画素を背景色 (既定: 緑 0,255,0) で塗りつぶす。
GPU (CUDA) での実行を想定している。CPU でも動くが 1 フレーム数十秒以上かかる。
"""

from __future__ import annotations

import glob
import json
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}
DONE_FILE = ".extract_done.txt"

# 途中再開時に推論し直すフレーム数。トラッカーの内部状態は保存せず、直近フレームの検出枠と
# 照合して個体 ID を引き継ぐ。1 フレームだけだと検出漏れに弱いので数フレーム使う
REPLAY_FRAMES = 5
REPLAY_IOU = 0.5

SAM3_REPO = "facebook/sam3"
SAM3_FILENAME = "sam3.pt"


@dataclass
class ExtractConfig:
    model: str = "models/sam3.pt"
    prompt: str = "sparrow"
    conf: float = 0.25
    imgsz: int = 1008
    frame_step: int = 1
    save_every: int = 1
    padding: float = 0.1
    min_size: int = 32
    background: tuple[int, int, int] = (0, 255, 0)  # RGB
    jpeg_quality: int = 95
    device: str = "auto"
    fp32: bool = False
    resume: bool = False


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


def segment_crop(frame: np.ndarray, mask: np.ndarray, xyxy, padding: float, bg_bgr) -> np.ndarray:
    """検出枠 (+padding) で切り出し、マスク外の画素を背景色で塗りつぶす。"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    pw, ph = (x2 - x1) * padding, (y2 - y1) * padding
    x1 = max(0, int(x1 - pw))
    y1 = max(0, int(y1 - ph))
    x2 = min(w, int(x2 + pw) + 1)
    y2 = min(h, int(y2 + ph) + 1)
    crop = np.empty((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    crop[:] = bg_bgr
    m = mask[y1:y2, x1:x2]
    crop[m] = frame[y1:y2, x1:x2][m]
    return crop


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@dataclass
class Progress:
    """1 本の動画の途中経過。1 フレーム処理するごとに保存する。"""

    settings: dict
    saved: int = 0
    track_ids: set[int] = field(default_factory=set)
    # 直近 REPLAY_FRAMES 回分の (フレーム番号, {個体 ID: 検出枠 xyxy})
    recent: deque = field(default_factory=lambda: deque(maxlen=REPLAY_FRAMES))

    def save(self, path: Path) -> None:
        data = {
            "settings": self.settings,
            "saved": self.saved,
            "track_ids": sorted(self.track_ids),
            "recent": [[f, [[i, box] for i, box in boxes.items()]] for f, boxes in self.recent],
        }
        # 書き込み中に中断されても壊れないように、別名で書いてから置き換える
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path, settings: dict) -> Progress | None:
        """途中経過を読む。無い・壊れている・設定が違う場合は None (最初から処理する)。"""
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            progress = cls(settings=data["settings"], saved=data["saved"], track_ids=set(data["track_ids"]))
            progress.recent.extend((f, dict(boxes)) for f, boxes in data["recent"])
            progress.recent[-1]
        except (ValueError, KeyError, TypeError, IndexError):
            logger.warning("途中経過が壊れているため最初から処理します: %s", path)
            return None
        if progress.settings != settings:
            logger.warning("前回と設定が異なるため最初から処理します: %s", path)
            return None
        return progress


class IdMapper:
    """途中再開後のトラッカーが振り直した ID を、中断前の個体 ID に対応付ける。"""

    def __init__(self, used_ids: set[int]):
        self.map: dict[int, int] = {}
        self.next_id = max(used_ids, default=0) + 1

    def match(self, boxes: dict[int, list[float]], known: dict[int, list[float]]) -> None:
        """同じフレームの中断前の検出枠 known と、重なりの大きい順に対応付ける。"""
        pairs = sorted(
            ((_iou(box, kbox), raw, kid) for raw, box in boxes.items() for kid, kbox in known.items()),
            reverse=True,
        )
        for iou, raw, kid in pairs:
            if iou >= REPLAY_IOU and raw not in self.map and kid not in self.map.values():
                self.map[raw] = kid

    def get(self, raw: int) -> int:
        """対応する個体 ID。中断前の個体と対応しなければ未使用の ID を割り当てる。"""
        if raw not in self.map:
            self.map[raw] = self.next_id
            self.next_id += 1
        return self.map[raw]


def progress_path(video: Path, out_dir: Path) -> Path:
    return out_dir / f".{video.name}.progress.json"


def ensure_sam3_weights(model: str) -> Path:
    """SAM3 の重みが無ければ HuggingFace からダウンロードする (要アクセス承認 + トークン)。"""
    path = Path(model)
    if path.is_file():
        return path
    logger.info("%s が無いため HuggingFace (%s) からダウンロードします", path, SAM3_REPO)
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(SAM3_REPO, SAM3_FILENAME, local_dir=path.parent)
    except Exception as e:  # 未承認・トークン無しなど
        raise FileNotFoundError(
            f"SAM3 の重みファイルを用意できません: {path}\n"
            f"https://huggingface.co/{SAM3_REPO} で利用申請して承認を受け、次のどちらかを行ってください。\n"
            "  - 環境変数 HF_TOKEN にアクセストークンを設定する (または `uv run hf auth login`)\n"
            f"  - {SAM3_FILENAME} を手動でダウンロードして --model で場所を指定する\n"
            f"原因: {e}"
        ) from e
    downloaded = Path(downloaded)
    if downloaded != path:
        downloaded.rename(path)
    return path


def _load_predictor(cfg: ExtractConfig):
    from ultralytics.models.sam import SAM3VideoSemanticPredictor

    class Predictor(SAM3VideoSemanticPredictor):
        """動画の途中 (skip_frames フレーム目) から推論を始められるようにした予測器。"""

        skip_frames = 0

        def setup_source(self, source):
            super().setup_source(source)
            # シークはコーデックによって位置がずれるので、先頭から読み飛ばす
            for _ in range(self.skip_frames):
                if not self.dataset.cap.grab():
                    break

    model_path = ensure_sam3_weights(cfg.model)
    overrides = dict(
        model=str(model_path),
        task="segment",
        mode="predict",
        conf=cfg.conf,
        imgsz=cfg.imgsz,
        vid_stride=cfg.frame_step,
        device=cfg.device,
        # GPU では FP16 で推論して高速化・省メモリ化する (CPU は常に FP32)
        quantize=None if cfg.fp32 or cfg.device == "cpu" else 16,
        save=False,
        verbose=False,
    )
    return Predictor(overrides=overrides)


def extract_video(predictor, video: Path, out_dir: Path, cfg: ExtractConfig) -> tuple[int, int]:
    """1本の動画を処理する。戻り値は (保存した画像数, 検出した個体数)。"""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        logger.error("動画を開けません: %s", video)
        return 0, 0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    bg_bgr = cfg.background[::-1]
    total = -(-n_frames // cfg.frame_step) if n_frames else None

    prog_path = progress_path(video, out_dir)
    settings = {
        k: getattr(cfg, k)
        for k in ("prompt", "conf", "imgsz", "frame_step", "save_every", "padding", "min_size")
    } | {"background": list(cfg.background)}
    progress = Progress.load(prog_path, settings) if cfg.resume else None
    mapper = None
    replay: dict[int, dict[int, list[float]]] = {}
    start = 0
    last_done = -1
    if progress:
        mapper = IdMapper(progress.track_ids)
        replay = dict(progress.recent)
        start = progress.recent[0][0]
        last_done = progress.recent[-1][0]
        logger.info("%s: フレーム %d まで処理済み。続きから再開します", video.name, last_done)
        # 中断時に書きかけだったフレームの画像は、ID が変わって重複しうるので消して作り直す
        for p in out_dir.glob(f"{glob.escape(stem)}_{last_done + cfg.frame_step:05d}_*.jpg"):
            p.unlink()
    else:
        progress = Progress(settings)
    predictor.skip_frames = start

    # 動画を渡すたびに推論状態 (トラッカー) は初期化されるので、個体 ID は動画ごとに振り直される
    results = predictor(source=str(video), text=[cfg.prompt], stream=True)
    for res in tqdm(results, total=total, initial=start // cfg.frame_step, desc=video.name, unit="f", leave=False):
        # ローダーは start, start+step, start+2*step, ... 番目のフレームを読む
        frame_idx = start + (predictor.dataset.frame - 1) * cfg.frame_step
        boxes, masks = res.boxes, res.masks
        detected: dict[int, list[float]] = {}  # 個体 ID -> 検出枠
        if boxes is not None and boxes.id is not None and masks is not None:
            detected = {int(i): box for i, box in zip(boxes.id.tolist(), boxes.xyxy.tolist())}
        if frame_idx <= last_done:  # 処理済みフレームは ID の対応付けだけに使う
            mapper.match(detected, replay.get(frame_idx, {}))
            continue
        if mapper:
            detected = {mapper.get(i): box for i, box in detected.items()}

        if detected and frame_idx % cfg.save_every == 0:
            frame = res.orig_img
            mask_arr = masks.data.cpu().numpy().astype(bool)
            if mask_arr.shape[1:] != frame.shape[:2]:
                mask_arr = np.stack([
                    cv2.resize(m.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
                    for m in mask_arr
                ])
            for xyxy, tid, mask in zip(detected.values(), detected, mask_arr):
                if min(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) < cfg.min_size or not mask.any():
                    continue
                crop = segment_crop(frame, mask, xyxy, cfg.padding, bg_bgr)
                name = f"{stem}_{frame_idx:05d}_{tid:03d}.jpg"
                cv2.imwrite(str(out_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
                progress.saved += 1

        progress.track_ids.update(detected)
        progress.recent.append((frame_idx, detected))
        progress.save(prog_path)

    return progress.saved, len(progress.track_ids)


def run_extract(input_path: Path, output: Path, recursive: bool, cfg: ExtractConfig) -> None:
    videos = find_videos(input_path, recursive)
    if not videos:
        logger.warning("動画ファイルが見つかりません: %s", input_path)
        return
    cfg.device = resolve_device(cfg.device)
    if cfg.device == "cpu":
        logger.warning("GPU が見つかりません。CPU では SAM3 は非常に遅くなります")
    logger.info("%d 本の動画を処理します (device=%s, prompt=%r)", len(videos), cfg.device, cfg.prompt)

    base = input_path if input_path.is_dir() else input_path.parent
    output.mkdir(parents=True, exist_ok=True)
    # 処理済み動画の一覧。処理途中の動画は progress_path() に途中経過があり、
    # Colab の切断などで中断しても --resume で続きのフレームから再開できる
    done_path = output / DONE_FILE
    done = set(done_path.read_text().splitlines()) if done_path.exists() else set()

    predictor = _load_predictor(cfg)

    for i, video in enumerate(videos, 1):
        rel = video.relative_to(base).as_posix()
        # 再帰探索時のファイル名衝突を避けるため、入力のサブディレクトリ構成を出力側に再現する
        out_dir = output / video.parent.relative_to(base)
        prog_path = progress_path(video, out_dir)
        # 途中経過が残っていれば、以前に処理済みでも (再処理が中断されたので) 続きを処理する
        if cfg.resume and rel in done and not prog_path.exists():
            logger.info("[%d/%d] %s: 処理済みのためスキップ", i, len(videos), video.name)
            continue
        saved, n_ids = extract_video(predictor, video, out_dir, cfg)
        if rel not in done:
            with done_path.open("a") as f:
                f.write(rel + "\n")
            done.add(rel)
        prog_path.unlink(missing_ok=True)
        if n_ids:
            logger.info("[%d/%d] %s: 個体 %d, 画像 %d 枚", i, len(videos), video.name, n_ids, saved)
        else:
            logger.info("[%d/%d] %s: すずめなし", i, len(videos), video.name)
