"""GenVideo-Val & GenVideo-100K manifest builder, robust 16-frame MP4 decoder, and Skyra Table 2 evaluator."""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random

import cv2
import numpy as np

GENVIDEO_VAL_ROOT = Path("/data/datasets/GenVideo-Val")
GENVIDEO_100K_ROOT = Path("/data/datasets/C2P-CLIP-DeepfakeDetection/Dataset/100k")
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Exact 10 fake generators from Skyra Paper Table 2 (in paper column order)
TABLE2_GENERATORS = [
    ("fake_ModelScope", "ModelScope"),
    ("fake_MorphStudio", "MorphStudio"),
    ("fake_MoonValley", "MoonValley"),
    ("fake_HotShot", "HotShot"),
    ("fake_Show_1", "Show1"),
    ("fake_Gen2", "Gen2"),
    ("fake_Crafter", "Crafter"),
    ("fake_Lavie", "Lavie"),
    ("fake_Sora", "Sora"),
    ("fake_WildScrape", "WildScrape"),
]


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_genvideo_val_manifest(out_path: Path = None) -> list[dict]:
    """Scan /data/datasets/GenVideo-Val for all 10 Table-2 fake generators + real_part."""
    rows = []
    # Real videos
    real_dir = GENVIDEO_VAL_ROOT / "real_part"
    real_vids = sorted(
        p for p in real_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    for p in real_vids:
        rel = str(p.relative_to(GENVIDEO_VAL_ROOT))
        rows.append(
            {
                "video_id": rel,
                "video_path": str(p),
                "generator": "real_part",
                "display_name": "Real",
                "label": 0,
                "video_sha256": _sha256_str(rel),
            }
        )
    # 10 Fake generators
    for dir_name, disp in TABLE2_GENERATORS:
        gdir = GENVIDEO_VAL_ROOT / dir_name
        vids = sorted(
            p for p in gdir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
        for p in vids:
            rel = str(p.relative_to(GENVIDEO_VAL_ROOT))
            rows.append(
                {
                    "video_id": rel,
                    "video_path": str(p),
                    "generator": dir_name,
                    "display_name": disp,
                    "label": 1,
                    "video_sha256": _sha256_str(rel),
                }
            )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    return rows


def build_genvideo_100k_2200_manifest(seed: int = 42, n_total: int = 2200) -> tuple[list[dict], list[dict]]:
    """Deterministically sample 2.2K items (1.1K fake + 1.1K real) from GenVideo-100K, split 2000 train / 200 dev.

    Uses fast os.scandir (supports both video files and frame-folder subdirectories) without slow rglob over 100k+ files.
    """
    rng = random.Random(seed)
    real_dirs = sorted(d for d in GENVIDEO_100K_ROOT.iterdir() if d.is_dir() and d.name.startswith("real_"))
    fake_dirs = sorted(d for d in GENVIDEO_100K_ROOT.iterdir() if d.is_dir() and d.name.startswith("fake_"))

    def _scan_dir_fast(d: Path, cap: int = 2500) -> list[Path]:
        """Collect up to `cap` video files or non-empty frame folders inside d quickly."""
        vids = []
        subdirs = []
        with os.scandir(d) as it:
            for entry in it:
                name_l = entry.name.lower()
                if entry.is_file():
                    if os.path.splitext(name_l)[1] in VIDEO_EXTS:
                        vids.append(Path(entry.path))
                elif entry.is_dir():
                    subdirs.append(Path(entry.path))
                if len(vids) >= cap or len(subdirs) >= cap * 2:
                    break
        if vids:
            vids.sort()
            return vids
        # If top-level contains subdirectories (frame folders or video subfolders), sample up to `cap`
        subdirs.sort()
        rng.shuffle(subdirs)
        out = []
        for sd in subdirs:
            if len(out) >= cap:
                break
            has_img = False
            found_vid = None
            try:
                with os.scandir(sd) as it2:
                    for e2 in it2:
                        if e2.is_file():
                            ext = os.path.splitext(e2.name.lower())[1]
                            if ext in VIDEO_EXTS:
                                found_vid = Path(e2.path)
                                break
                            if ext in IMG_EXTS:
                                has_img = True
                                break
            except OSError:
                continue
            if found_vid is not None:
                out.append(found_vid)
            elif has_img:
                out.append(sd)
        return out

    def _sample_balanced(dirs: list[Path], target: int, label: int) -> list[dict]:
        per_dir_vids = {}
        cap_per_dir = max(400, (target // max(len(dirs), 1)) * 2)
        for d in dirs:
            vids = _scan_dir_fast(d, cap=cap_per_dir)
            if vids:
                rng.shuffle(vids)
                per_dir_vids[d.name] = vids
        picked = []
        names = sorted(per_dir_vids.keys())
        idx_map = {k: 0 for k in names}
        while len(picked) < target:
            progressed = False
            for name in names:
                if len(picked) >= target:
                    break
                i = idx_map[name]
                if i < len(per_dir_vids[name]):
                    p = per_dir_vids[name][i]
                    idx_map[name] = i + 1
                    rel = str(p.relative_to(GENVIDEO_100K_ROOT))
                    picked.append(
                        {
                            "video_id": rel,
                            "video_path": str(p),
                            "generator": name,
                            "label": label,
                            "video_sha256": _sha256_str("100k::" + rel),
                        }
                    )
                    progressed = True
            if not progressed:
                break
        return picked

    n_half = n_total // 2
    reals = _sample_balanced(real_dirs, n_half, 0)
    fakes = _sample_balanced(fake_dirs, n_half, 1)
    rng.shuffle(reals)
    rng.shuffle(fakes)
    n_dev_half = 100
    dev = reals[:n_dev_half] + fakes[:n_dev_half]
    train = reals[n_dev_half:] + fakes[n_dev_half:]
    rng.shuffle(train)
    rng.shuffle(dev)
    return train, dev


def _resize_short_256(im: np.ndarray) -> np.ndarray:
    h, w = im.shape[:2]
    m = min(h, w)
    if m == 256:
        return im
    interp = cv2.INTER_AREA if m > 256 else cv2.INTER_CUBIC
    new_w = max(2, int(round(w * 256.0 / m)))
    new_h = max(2, int(round(h * 256.0 / m)))
    return cv2.resize(im, (new_w, new_h), interpolation=interp)


def decode_video_16f(video_path: str) -> tuple[list[np.ndarray], list[float]]:
    """Decode 16 uniform BGR frames (resized to short-side 256p) + timestamps from an MP4 file OR a frame folder.

    Handles short videos (<16 frames, e.g. 8-frame HotShot) and non-seekable streams gracefully.
    """
    vp = Path(video_path)
    if vp.is_dir():
        imgs = sorted(p for p in vp.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not imgs:
            raise ValueError(f"Empty frame dir: {video_path}")
        sel = np.linspace(0, len(imgs) - 1, 16).round().astype(int).tolist()
        frames = []
        for idx in sel:
            im = cv2.imread(str(imgs[idx]))
            if im is None:
                raise ValueError(f"Corrupt frame: {imgs[idx]}")
            frames.append(_resize_short_256(im))
        times = [round(i / 8.0, 2) for i in sel]
        return frames, times

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps <= 0.1 or fps > 240.0:
        fps = 8.0
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frames = []
    idxs_used = []
    if 0 < cnt <= 120:
        # Read sequentially for 100% exact frame indexing on short/medium clips
        all_f = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            all_f.append(f)
        cap.release()
        if not all_f:
            raise ValueError(f"Zero decoded frames: {video_path}")
        sel = np.linspace(0, len(all_f) - 1, 16).round().astype(int).tolist()
        frames = [_resize_short_256(all_f[i]) for i in sel]
        idxs_used = sel
    elif cnt > 120:
        sel = np.linspace(0, cnt - 1, 16).round().astype(int).tolist()
        ok_all = True
        for i in sel:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if not ok or f is None:
                ok_all = False
                break
            frames.append(_resize_short_256(f))
            idxs_used.append(int(i))
        cap.release()
        if not ok_all or len(frames) < 16:
            # Sequential fallback
            cap = cv2.VideoCapture(video_path)
            all_f = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                all_f.append(f)
            cap.release()
            if not all_f:
                raise ValueError(f"Zero decoded frames (fallback): {video_path}")
            sel = np.linspace(0, len(all_f) - 1, 16).round().astype(int).tolist()
            frames = [_resize_short_256(all_f[i]) for i in sel]
            idxs_used = sel
    else:
        # Unknown frame count: read sequentially
        all_f = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            all_f.append(f)
        cap.release()
        if not all_f:
            raise ValueError(f"Zero decoded frames (unknown cnt): {video_path}")
        sel = np.linspace(0, len(all_f) - 1, 16).round().astype(int).tolist()
        frames = [_resize_short_256(all_f[i]) for i in sel]
        idxs_used = sel

    times = [round(i / fps, 2) for i in idxs_used]
    return frames, times


def load_genvideo_batch_v5(rows: list[dict], canon_mode: str = "dup5_crf23", workers: int = 8) -> list[list[np.ndarray]]:
    """Decode & canonicalize a batch of GenVideo MP4s for v5_l2 in parallel."""
    from canon_io_v5 import canonicalize_bgr_h264

    def _one(r):
        bgrs, _ = decode_video_16f(r["video_path"])
        return canonicalize_bgr_h264(bgrs, mode=canon_mode)

    with ThreadPoolExecutor(max_workers=min(workers, len(rows))) as ex:
        return list(ex.map(_one, rows))


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    sum_pos = ranks[y_true == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def evaluate_genvideo_table2(
    rows: list[dict],
    scores: list[float],
    preds: list[int] = None,
    thr: float = 0.0,
) -> dict:
    """Compute exact Skyra Paper Table 2 metrics (balanced 1:1 per generator against real_part).

    For each generator g with recall R_g and real_part specificity S_r (FPR = 1 - S_r):
      Acc_g = 0.5 * (R_g + S_r)
      F1_g  = 2 * R_g / (1 + R_g + (1 - S_r))
    This is the exact deterministic expectation of 1:1 Real:Fake pairing per generator.
    """
    assert len(rows) == len(scores)
    if preds is None:
        preds = [1 if s > thr else 0 for s in scores]

    real_idx = [i for i, r in enumerate(rows) if int(r["label"]) == 0]
    real_preds = np.array([preds[i] for i in real_idx], dtype=np.int64)
    real_scores = np.array([scores[i] for i in real_idx], dtype=np.float64)
    spec = float((real_preds == 0).mean())
    fpr = 1.0 - spec

    per_gen = {}
    accs, recs, f1s, aurocs = [], [], [], []
    for dir_name, disp in TABLE2_GENERATORS:
        idx = [i for i, r in enumerate(rows) if r["generator"] == dir_name]
        if not idx:
            continue
        fp = np.array([preds[i] for i in idx], dtype=np.int64)
        fs = np.array([scores[i] for i in idx], dtype=np.float64)
        rec = float((fp == 1).mean())
        acc = 0.5 * (rec + spec)
        denom = 1.0 + rec + fpr
        f1 = (2.0 * rec / denom) if denom > 0 else 0.0
        auc = _auroc(
            np.concatenate([np.zeros(len(real_scores)), np.ones(len(fs))]),
            np.concatenate([real_scores, fs]),
        )
        per_gen[disp] = {
            "n_fake": len(idx),
            "acc": round(acc * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "auroc": round(auc * 100.0, 2),
        }
        accs.append(acc)
        recs.append(rec)
        f1s.append(f1)
        aurocs.append(auc)

    return {
        "n_real": len(real_idx),
        "spec": round(spec * 100.0, 2),
        "fpr": round(fpr * 100.0, 2),
        "avg_acc": round(float(np.mean(accs)) * 100.0, 2),
        "avg_recall": round(float(np.mean(recs)) * 100.0, 2),
        "avg_f1": round(float(np.mean(f1s)) * 100.0, 2),
        "avg_auroc": round(float(np.mean(aurocs)) * 100.0, 2),
        "per_generator": per_gen,
    }
