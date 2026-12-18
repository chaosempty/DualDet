"""Codec-Equalizing H.264 (yuv420p) Canonicalizer & Anti-Aliased Multi-Thread Frame Loader for v5.

Eliminates the 4:4:4 lossless-PNG vs 4:2:0 H.264 chroma/DCT domain gap that caused HD-VILA false positives,
while keeping inputs 100% self-contained per test video (works identically on 16-PNG folders and MP4s).
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

SHM_DIR = "/dev/shm" if os.path.isdir("/dev/shm") else None


def canonicalize_bgr_h264(bgr_frames: list[np.ndarray], mode: str = "dup5_crf23", crf_override: int = None) -> list[np.ndarray]:
    """Deterministically pass 16 BGR frames through libx264 yuv420p so 4:4:4 chroma & raw VAE noise are equalized."""
    if mode == "none":
        return [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bgr_frames]

    h, w = bgr_frames[0].shape[:2]
    # libx264 yuv420p requires even height and width; pad 1px edge if odd (e.g. 256x455 -> 256x456, matching MP4!)
    pad_b = h % 2
    pad_r = w % 2
    if pad_b or pad_r:
        even_frames = [cv2.copyMakeBorder(im, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE) for im in bgr_frames]
    else:
        even_frames = bgr_frames
    he, we = even_frames[0].shape[:2]

    if mode == "dup5_crf23":
        crf = crf_override if crf_override is not None else 23
        # Match ViF-Bench/source_videos 80-frame 16-fps crf=23 yuv420p stream
        feed = [im for im in even_frames for _ in range(5)]
        pick_indices = [i * 5 + 2 for i in range(len(even_frames))]
        extra_args = ["-crf", str(crf), "-preset", "fast"]
    elif mode == "intra_crf23":
        crf = crf_override if crf_override is not None else 23
        feed = even_frames
        pick_indices = list(range(len(even_frames)))
        extra_args = ["-crf", str(crf), "-g", "1", "-preset", "fast"]
    elif mode == "gop4_crf22":
        crf = crf_override if crf_override is not None else 22
        feed = even_frames
        pick_indices = list(range(len(even_frames)))
        extra_args = ["-crf", str(crf), "-g", "4", "-bf", "0", "-preset", "fast"]
    else:
        raise ValueError(f"Unknown canonicalizer mode: {mode}")

    fd, tmp_name = tempfile.mkstemp(suffix=".mp4", dir=SHM_DIR)
    os.close(fd)
    try:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{we}x{he}", "-r", "16",
            "-i", "-",
            "-c:v", "libx264", *extra_args,
            "-pix_fmt", "yuv420p", "-threads", "1",
            tmp_name,
        ]
        raw = b"".join(np.ascontiguousarray(im).tobytes() for im in feed)
        subprocess.run(cmd, input=raw, check=True)

        cap = cv2.VideoCapture(tmp_name)
        decoded = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            decoded.append(frame)
        cap.release()
        if len(decoded) < max(pick_indices) + 1:
            raise RuntimeError(f"Decoded {len(decoded)} frames, expected >= {max(pick_indices) + 1}")
        return [cv2.cvtColor(decoded[idx], cv2.COLOR_BGR2RGB) for idx in pick_indices]
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def synthesize_444_hd_probe(bgr_frames: list[np.ndarray]) -> list[np.ndarray]:
    """Simulate a 720p -> 256p lossless 4:4:4 HD Real video from a D-dev Real clip ( BEFORE canonicalization! ).

    How: Upsample 2x, bilateral-deblock 8x8 H.264 boundaries, apply crisp unsharp detail + subtle independent RGB
    sensor micro-grain, and downsample back to 256p so the resulting PNG has full 4:4:4 chroma & high Laplacian (~900)
    just like HD-VILA lossless PNGs!
    """
    rng = np.random.default_rng(12345)
    out = []
    for im in bgr_frames:
        h, w = im.shape[:2]
        # 1. Deblock existing 360p H.264 macroblocks while keeping edges sharp
        deb = cv2.bilateralFilter(im, d=5, sigmaColor=18, sigmaSpace=18)
        # 2. Upsample to 720p-like grid, sharpen edges, add subtle 4:4:4 RGB sensor grain, downsample with INTER_AREA
        up = cv2.resize(deb, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.3)
        sharp = cv2.addWeighted(up, 1.75, blur, -0.75, 0)
        grain = rng.normal(0.0, 2.2, sharp.shape)
        hd_sim = np.clip(sharp.astype(np.float32) + grain, 0, 255).astype(np.uint8)
        down = cv2.resize(hd_sim, (w, h), interpolation=cv2.INTER_AREA)
        out.append(down)
    return out


def load_frames_v5(
    row: dict,
    canon_mode: str = "dup5_crf23",
    perturb: str = None,
    train_aug: bool = False,
    hd_probe: bool = False,
    step_seed: int = 0,
) -> list[np.ndarray]:
    """Load 16 frames from PNG folder (or MP4 if source_videos manifest), apply optional probe/perturb, then canonicalize."""
    rng = np.random.default_rng((int(row["video_sha256"][:15], 16) ^ 20261201 ^ step_seed) & 0xFFFFFFFFFFFF)

    if "video_path" in row and "frames" not in row:
        # Official MP4 manifest (test_v001.json): decode 16 uniform frames directly
        cap = cv2.VideoCapture(row["video_path"])
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, cnt - 1, 16).round().astype(int).tolist()
        rgb = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, f = cap.read()
            if not ok:
                cap.release()
                raise ValueError(f"Failed MP4 read: {row['video_path']} @ {idx}")
            rgb.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        return rgb

    bgrs = []
    for fn in row["frames"]:
        p = Path(row["directory"]) / fn
        im = cv2.imread(str(p))
        if im is None:
            raise ValueError(f"Missing frame: {p}")
        h, w = im.shape[:2]
        if min(h, w) != 256:
            # ALWAYS use anti-aliased INTER_AREA when downsampling!
            interp = cv2.INTER_AREA if min(h, w) > 256 else cv2.INTER_CUBIC
            im = cv2.resize(im, (w * 256 // min(h, w), h * 256 // min(h, w)), interpolation=interp)
        bgrs.append(im)

    if hd_probe:
        bgrs = synthesize_444_hd_probe(bgrs)

    crf_override = None
    if train_aug:
        p_seed = (int(hashlib.sha256(row.get("pair_id", row["video_id"]).encode()).hexdigest()[:15], 16) ^ step_seed) & 0xFFFFFFFFFFFF
        p_rng = np.random.default_rng(p_seed)
        # Pair-synchronized CRF & scale augmentation so Real & Fake experience identical codec/resolution distribution
        crf_override = int(p_rng.integers(19, 28))
        u = float(p_rng.random())
        if u < 0.25:
            scale = float(p_rng.uniform(0.72, 1.25))
            interp_first = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            bgrs = [
                cv2.resize(
                    cv2.resize(im, (max(32, round(im.shape[1] * scale)), max(32, round(im.shape[0] * scale))), interpolation=interp_first),
                    (im.shape[1], im.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
                for im in bgrs
            ]
        elif u < 0.45:
            amt = float(p_rng.uniform(0.35, 1.10))
            bgrs = [
                np.clip(cv2.addWeighted(im, 1.0 + amt, cv2.GaussianBlur(im, (0, 0), sigmaX=1.2), -amt, 0), 0, 255).astype(np.uint8)
                for im in bgrs
            ]
    elif perturb == "jpeg":
        out = []
        for im in bgrs:
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 75])
            assert ok
            out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
        bgrs = out
    elif perturb == "noise":
        bgrs = [np.clip(im.astype(float) + rng.normal(0, 10, im.shape), 0, 255).round().astype(np.uint8) for im in bgrs]
    elif perturb == "zoom":
        out = []
        for im in bgrs:
            h, w = im.shape[:2]
            dy, dx = max(1, h // 12), max(1, w // 12)
            out.append(cv2.resize(im[dy : h - dy, dx : w - dx], (w, h), interpolation=cv2.INTER_CUBIC))
        bgrs = out

    return canonicalize_bgr_h264(bgrs, mode=canon_mode, crf_override=crf_override)


def load_batch_parallel(rows: list[dict], max_workers: int = 4, **kwargs) -> list[list[np.ndarray]]:
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(load_frames_v5, r, **kwargs) for r in rows]
        return [f.result() for f in futs]
