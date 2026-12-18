"""GenVideo-Val (DeMamba) Full Evaluation & 2.2K-Sample GenVideo-100K Adaptation Orchestrator for v7.

Follows Skyra Paper (CVPR 2026) Table 2 exact protocol:
  Phase 1: Run frozen v5_l2 (lambda2 + VoVa_Full_fp075) on GenVideo-Val (9,302 videos) & cache FP16 features.
  Phase 2: Run Skyra-RL on GenVideo-Val -> evaluate Zero-Shot v7 (HybridOR / SoftOR / MaxOR) vs Skyra-RL (71.78% Acc / 59.00% F1).
  Phase 3: Adapt ONLY the lightweight VoVa-D3 adapter (~2M params) on 2.2K randomly selected GenVideo-100K videos
           (2,000 train + 200 dev, matching Skyra-RL-GenVideo's exact 2.2K budget, 0% GenVideo-Val leakage)
           -> evaluate Adapted v7-GenVideo2.2K vs Skyra-RL-GenVideo (91.00% Acc / 90.00% F1).
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "genvideo"
FEAT_VAL_DIR = OUT_DIR / "v5_l2_val_feats"
FEAT_100K_DIR = OUT_DIR / "v5_l2_100k_feats"
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")
TRAIN_PY = "/data/dualdet/ai/deepvrm_video_v001/env_v001/bin/python"
SKYRA_PY = "/opt/conda/envs/skyra/bin/python"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V5_DIR))

from genvideo_io import (
    build_genvideo_100k_2200_manifest,
    build_genvideo_val_manifest,
    evaluate_genvideo_table2,
    load_genvideo_batch_v5,
)


def emit(event: str, **kw):
    print(json.dumps({"event": event, **kw}, ensure_ascii=False), flush=True)


def wait_and_lock_idle_gpus(max_gpus: int = 2, max_mib: int = 1500) -> tuple[list[str], list]:
    """Wait for 1..max_gpus idle GPUs and hold non-blocking flock locks so parallel jobs don't collide."""
    def _scan():
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        res = []
        for line in out.strip().splitlines():
            idx, mem, util = [x.strip() for x in line.split(",")]
            if int(mem) <= max_mib and int(util) <= 5:
                res.append(idx)
        return res

    while True:
        c1 = set(_scan())
        if c1:
            time.sleep(5)
            c2 = set(_scan())
            common = sorted(c1 & c2, key=int)
            locked_gpus, fds = [], []
            for g in common:
                fd = open(f"/tmp/v7_gpu_{g}.lock", "w")
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked_gpus.append(g)
                    fds.append(fd)
                    if len(locked_gpus) >= max_gpus:
                        break
                except BlockingIOError:
                    fd.close()
            if locked_gpus:
                return locked_gpus, fds
        emit("genvideo_v7_waiting_for_idle_gpu", max_mib=max_mib)
        time.sleep(30)


def release_locks(fds: list):
    for fd in fds:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
            fd.close()
        except Exception:
            pass


def extract_v5_worker(manifest_path: str, feat_dir: str, scores_jsonl: str, chunk_size: int = 500):
    """Extract lambda2 (s_base, vo_f, va_f) FP16 chunks AND score with frozen VoVa_Full_fp075."""
    from pipeline_v5 import DualTowerScorer, get_canon_mode
    from vova_d3_adapter import VoVaDebiasedD3Adapter

    torch.set_num_threads(4)
    canon_mode = get_canon_mode()
    rows = json.loads(Path(manifest_path).read_text())
    fdir = Path(feat_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    sp = Path(scores_jsonl)
    sp.parent.mkdir(parents=True, exist_ok=True)

    done = [json.loads(l) for l in sp.read_text().splitlines() if l.strip()] if sp.is_file() else []
    n_chunks = (len(rows) + chunk_size - 1) // chunk_size
    if len(done) == len(rows) and all((fdir / f"chunk_{c:03d}.pt").is_file() for c in range(n_chunks)):
        emit("v5_genvideo_cached", manifest=manifest_path, n=len(rows))
        return

    scorer = DualTowerScorer("lambda2")
    ck = torch.load(V5_DIR / "track_a_lambda2/VoVa_Full_fp075.pt", map_location="cuda", weights_only=True)
    kw = {k: v for k, v in ck["config"].items() if k not in ("shuffle", "fp_weight")}
    adapter = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **kw).cuda().eval()
    adapter.load_state_dict(ck["model"])

    # Process chunk by chunk so both features and JSONL are 100% resumable and aligned
    start_chunk = 0
    while start_chunk < n_chunks and (fdir / f"chunk_{start_chunk:03d}.pt").is_file():
        start_chunk += 1

    # Rewrite JSONL up to start_chunk * chunk_size if needed so it stays strictly aligned
    aligned_n = min(len(rows), start_chunk * chunk_size)
    if len(done) != aligned_n:
        with sp.open("w", encoding="utf-8") as f:
            for r in done[:aligned_n]:
                f.write(json.dumps(r) + "\n")
        done = done[:aligned_n]

    for c in range(start_chunk, n_chunks):
        s_idx = c * chunk_size
        e_idx = min(len(rows), (c + 1) * chunk_size)
        sub_rows = rows[s_idx:e_idx]
        s_bases, vo_list, va_list, labels, shas = [], [], [], [], []
        chunk_recs = []

        for i in range(0, len(sub_rows), 8):
            batch = sub_rows[i : i + 8]
            rgbs = load_genvideo_batch_v5(batch, canon_mode=canon_mode, workers=8)
            for r, rgb in zip(batch, rgbs):
                s_base, vo_f, va_f = scorer.score_and_extract(rgb, fps=3.0, need_vo=True, need_va=True)
                with torch.inference_mode():
                    sc = float(
                        adapter(
                            vo_f.to("cuda", dtype=torch.float32),
                            va_f.to("cuda", dtype=torch.float32),
                            torch.tensor(s_base, device="cuda"),
                        )["s_final"].item()
                    )
                s_bases.append(float(s_base))
                vo_list.append(vo_f.detach().cpu().to(torch.float16))
                va_list.append(va_f.detach().cpu().to(torch.float16))
                labels.append(int(r["label"]))
                shas.append(r["video_sha256"])
                chunk_recs.append(
                    {
                        "video_id": r["video_id"],
                        "generator": r["generator"],
                        "label": int(r["label"]),
                        "video_sha256": r["video_sha256"],
                        "s_base": round(float(s_base), 6),
                        "score": round(sc, 6),
                    }
                )

        torch.save(
            {
                "s_base": torch.tensor(s_bases, dtype=torch.float32),
                "vo_f": torch.stack(vo_list, dim=0),
                "va_f": torch.stack(va_list, dim=0),
                "labels": torch.tensor(labels, dtype=torch.long),
                "video_sha256": shas,
            },
            fdir / f"chunk_{c:03d}.pt",
        )
        with sp.open("a", encoding="utf-8") as f:
            for rec in chunk_recs:
                f.write(json.dumps(rec) + "\n")
        emit("v5_genvideo_progress", chunk=c + 1, total_chunks=n_chunks, done=e_idx, total=len(rows))


def _load_all_chunks(feat_dir: Path, n_rows: int, chunk_size: int = 500) -> dict:
    n_chunks = (n_rows + chunk_size - 1) // chunk_size
    s_b, vo, va, y, shas = [], [], [], [], []
    for c in range(n_chunks):
        d = torch.load(feat_dir / f"chunk_{c:03d}.pt", map_location="cpu", weights_only=False)
        s_b.append(d["s_base"])
        vo.append(d["vo_f"])
        va.append(d["va_f"])
        y.append(d["labels"])
        shas.extend(d["video_sha256"])
    return {
        "s_base": torch.cat(s_b, dim=0),
        "vo_f": torch.cat(vo, dim=0),
        "va_f": torch.cat(va, dim=0),
        "labels": torch.cat(y, dim=0),
        "video_sha256": shas,
    }


def train_and_eval_2k_adapter(val_rows: list[dict], sky_rows: list[dict], frozen: dict) -> dict:
    """Train VoVaDebiasedD3Adapter on 2,000 GenVideo-100K videos, calibrate on 200 100K-dev, eval on GenVideo-Val."""
    from vova_d3_adapter import VoVaDebiasedD3Adapter

    split = json.loads((OUT_DIR / "genvideo_100k_2200_split.json").read_text())
    n_train = len(split["train"])
    n_dev = len(split["dev"])
    all_100k = _load_all_chunks(FEAT_100K_DIR, n_train + n_dev)

    tr_sb = all_100k["s_base"][:n_train]
    tr_vo = all_100k["vo_f"][:n_train]
    tr_va = all_100k["va_f"][:n_train]
    tr_y = all_100k["labels"][:n_train]

    dv_sb = all_100k["s_base"][n_train:]
    dv_vo = all_100k["vo_f"][n_train:]
    dv_va = all_100k["va_f"][n_train:]
    dv_y = all_100k["labels"][n_train:]

    # Initialize from our frozen ViF-CoT-4K VoVa_Full_fp075 adapter (mirrors Skyra-SFT -> Skyra-RL-GenVideo!)
    ck = torch.load(V5_DIR / "track_a_lambda2/VoVa_Full_fp075.pt", map_location="cuda", weights_only=True)
    kw = {k: v for k, v in ck["config"].items() if k not in ("shuffle", "fp_weight")}
    model = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **kw).cuda()
    model.load_state_dict(ck["model"])

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 64
    rng = np.random.default_rng(42)

    best_dev_acc = -1.0
    best_state = None
    best_dev_scores = None

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_train)
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            vo = tr_vo[idx].to("cuda", dtype=torch.float32)
            va = tr_va[idx].to("cuda", dtype=torch.float32)
            sb = tr_sb[idx].to("cuda", dtype=torch.float32)
            y = tr_y[idx].to("cuda", dtype=torch.float32)

            out = model(vo, va, sb)["s_final"]
            # Asymmetric BCE with higher FP penalty (0.75 on real, matching VoVa_Full_fp075)
            bce = F.binary_cross_entropy_with_logits(out, y, reduction="none")
            w = torch.where(y < 0.5, torch.full_like(y, 1.5), torch.ones_like(y))
            loss = (bce * w).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            dv_scores = []
            for i in range(0, n_dev, 64):
                out = model(
                    dv_vo[i : i + 64].to("cuda", dtype=torch.float32),
                    dv_va[i : i + 64].to("cuda", dtype=torch.float32),
                    dv_sb[i : i + 64].to("cuda", dtype=torch.float32),
                )["s_final"]
                dv_scores.append(out.cpu().numpy())
            dv_scores = np.concatenate(dv_scores)
            dv_pred = (dv_scores > 0.0).astype(np.int64)
            dv_yn = dv_y.numpy()
            rec = float((dv_pred[dv_yn == 1] == 1).mean())
            spec = float((dv_pred[dv_yn == 0] == 0).mean())
            bacc = 0.5 * (rec + spec)
            if bacc > best_dev_acc:
                best_dev_acc = bacc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_dev_scores = dv_scores.copy()

    torch.save({"model": best_state, "config": ck["config"], "dev_bacc": best_dev_acc}, OUT_DIR / "VoVa_GenVideo2k.pt")
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()

    # Calibrate 100k-dev mid & span strictly on the 200 100k-dev videos (0% GenVideo-Val leakage!)
    dv_yn = dv_y.numpy()
    r_med = float(np.median(best_dev_scores[dv_yn == 0]))
    f_med = float(np.median(best_dev_scores[dv_yn == 1]))
    v5_mid = 0.5 * (r_med + f_med)
    v5_span = max(0.5 * (f_med - r_med), 1.0)

    # Score all 9,302 GenVideo-Val videos using cached FP16 features
    val_feats = _load_all_chunks(FEAT_VAL_DIR, len(val_rows))
    assert val_feats["video_sha256"] == [r["video_sha256"] for r in val_rows]
    val_scores = []
    with torch.inference_mode():
        for i in range(0, len(val_rows), 128):
            out = model(
                val_feats["vo_f"][i : i + 128].to("cuda", dtype=torch.float32),
                val_feats["va_f"][i : i + 128].to("cuda", dtype=torch.float32),
                val_feats["s_base"][i : i + 128].to("cuda", dtype=torch.float32),
            )["s_final"]
            val_scores.append(out.cpu().numpy())
    v5_2k = np.concatenate(val_scores)

    # Evaluate standalone + fused with Skyra-RL
    m_sky = frozen["skyra_dev_stats"]["mid"]
    sp_sky = frozen["skyra_dev_stats"]["span"]
    z1 = (np.array([r["score"] for r in sky_rows], dtype=np.float64) - m_sky) / sp_sky
    z2_raw = v5_2k / v5_span
    z2_cal = (v5_2k - v5_mid) / v5_span

    res = {
        "dev_200_bacc": round(best_dev_acc * 100.0, 2),
        "dev_200_cal": {"real_med": r_med, "fake_med": f_med, "mid": v5_mid, "span": v5_span},
        "v5_l2_GenVideo2k_raw0": evaluate_genvideo_table2(val_rows, v5_2k.tolist(), thr=0.0),
        "v5_l2_GenVideo2k_devcal": evaluate_genvideo_table2(val_rows, z2_cal.tolist(), thr=0.0),
        "v7_GenVideo2k_HybridOR": evaluate_genvideo_table2(
            val_rows, (0.5 * np.maximum(z1, z2_cal) + 0.25 * (z1 + z2_cal)).tolist(), thr=0.0
        ),
        "v7_GenVideo2k_MaxOR": evaluate_genvideo_table2(val_rows, np.maximum(z1, z2_cal).tolist(), thr=0.0),
        "v7_GenVideo2k_Mean": evaluate_genvideo_table2(val_rows, (0.5 * (z1 + z2_cal)).tolist(), thr=0.0),
        "v7_GenVideo2k_HybridOR_raw0": evaluate_genvideo_table2(
            val_rows, (0.5 * np.maximum(z1, z2_raw) + 0.25 * (z1 + z2_raw)).tolist(), thr=0.0
        ),
    }
    return res


def eval_zeroshot_v7(val_rows: list[dict], sky_rows: list[dict], v5_rows: list[dict], frozen: dict) -> dict:
    assert len(val_rows) == len(sky_rows) == len(v5_rows)
    assert [r["video_sha256"] for r in val_rows] == [r["video_sha256"] for r in sky_rows]
    assert [r["video_sha256"] for r in val_rows] == [r["video_sha256"] for r in v5_rows]

    m_sky = frozen["skyra_dev_stats"]["mid"]
    sp_sky = frozen["skyra_dev_stats"]["span"]
    sp_l2 = frozen["models"]["v5_l2"]["v5_dev_span"]
    sor_cfg = frozen["models"]["v5_l2"]["soft_or_params"]

    sky_sc = np.array([r["score"] for r in sky_rows], dtype=np.float64)
    sky_ans = [1 if r["answer"].lower() == "fake" else 0 for r in sky_rows]
    v5_sc = np.array([r["score"] for r in v5_rows], dtype=np.float64)

    z1 = (sky_sc - m_sky) / sp_sky
    z2 = v5_sc / sp_l2

    s_hyb = 0.5 * np.maximum(z1, z2) + 0.25 * (z1 + z2)
    s_max = np.maximum(z1, z2)
    s_mean = 0.5 * (z1 + z2)
    beta = float(sor_cfg["beta"])
    b1, b2, tau = float(sor_cfg["b1"]), float(sor_cfg["b2"]), float(sor_cfg["tau"])
    a1, a2 = beta * (z1 + b1), beta * (z2 + b2)
    m = np.maximum(a1, a2)
    s_sor = (m + np.log(np.exp(a1 - m) + np.exp(a2 - m))) / beta - tau

    return {
        "Skyra_RL_answer": evaluate_genvideo_table2(val_rows, sky_sc.tolist(), preds=sky_ans),
        "Skyra_RL_z1": evaluate_genvideo_table2(val_rows, z1.tolist(), thr=0.0),
        "v5_l2_zeroshot": evaluate_genvideo_table2(val_rows, v5_sc.tolist(), thr=0.0),
        "DevCal_v5_l2_HybridOR": evaluate_genvideo_table2(val_rows, s_hyb.tolist(), thr=0.0),
        "DevCal_v5_l2_MaxOR": evaluate_genvideo_table2(val_rows, s_max.tolist(), thr=0.0),
        "DevCal_v5_l2_soft_or": evaluate_genvideo_table2(val_rows, s_sor.tolist(), thr=0.0),
        "DevCal_v5_l2_mean": evaluate_genvideo_table2(val_rows, s_mean.tolist(), thr=0.0),
    }


def merge_skyra_shards(manifest_rows: list[dict], num_shards: int, tag: str = "val") -> Path:
    merged = OUT_DIR / f"skyra_rl_{tag}_rescored.jsonl"
    if num_shards == 1:
        return merged
    by_sha = {}
    for s in range(num_shards):
        p = OUT_DIR / f"skyra_rl_{tag}_s{s}of{num_shards}_rescored.jsonl"
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                by_sha[r["video_sha256"]] = r
    assert len(by_sha) == len(manifest_rows), f"Expected {len(manifest_rows)}, got {len(by_sha)}"
    with merged.open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(by_sha[r["video_sha256"]], ensure_ascii=False) + "\n")
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-v5", action="store_true")
    ap.add_argument("--manifest", type=str)
    ap.add_argument("--feat-dir", type=str)
    ap.add_argument("--scores-jsonl", type=str)
    ap.add_argument("--skip-2k", action="store_true")
    args = ap.parse_args()

    if args.worker_v5:
        extract_v5_worker(args.manifest, args.feat_dir, args.scores_jsonl)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_manifest_p = OUT_DIR / "genvideo_val_manifest.json"
    if not val_manifest_p.is_file():
        val_rows = build_genvideo_val_manifest(val_manifest_p)
    else:
        val_rows = json.loads(val_manifest_p.read_text())

    split_p = OUT_DIR / "genvideo_100k_2200_split.json"
    all_100k_manifest_p = OUT_DIR / "genvideo_100k_2200_manifest.json"
    if not split_p.is_file():
        tr, dv = build_genvideo_100k_2200_manifest(seed=42, n_total=2200)
        split_p.write_text(json.dumps({"train": tr, "dev": dv}, indent=2, ensure_ascii=False))
        all_100k_manifest_p.write_text(json.dumps(tr + dv, indent=2, ensure_ascii=False))

    frozen = json.loads((ROOT / "FROZEN_DECISION_v7_DEV.json").read_text())
    emit("genvideo_v7_start", n_val=len(val_rows))

    # Wait for 1-2 idle GPUs with non-blocking flock locks
    gpus, locks = wait_and_lock_idle_gpus(max_gpus=2)
    emit("genvideo_v7_acquired_gpus", gpus=gpus)
    try:
        v5_val_jsonl = OUT_DIR / "v5_l2_genvideo_val.jsonl"
        sky_val_jsonl = OUT_DIR / "skyra_rl_val_rescored.jsonl"

        if len(gpus) >= 2:
            # Run v5_l2 extraction on GPU 0 and Skyra-RL on GPU 1 in parallel!
            e0 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0])
            e1 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[1])
            p_v5 = subprocess.Popen(
                [
                    TRAIN_PY, "-Bu", str(ROOT / "eval_genvideo_v7.py"),
                    "--worker-v5",
                    "--manifest", str(val_manifest_p),
                    "--feat-dir", str(FEAT_VAL_DIR),
                    "--scores-jsonl", str(v5_val_jsonl),
                ],
                env=e0,
            )
            p_sky = subprocess.Popen(
                [
                    SKYRA_PY, "-Bu", str(ROOT / "score_skyra_genvideo.py"),
                    "--manifest", str(val_manifest_p),
                    "--shard-id", "0", "--num-shards", "1", "--tag", "val",
                ],
                env=e1,
            )
            rc0 = p_v5.wait()
            if rc0 != 0:
                p_sky.terminate()
                raise RuntimeError(f"v5_l2 GenVideo worker failed: rc={rc0}")
            # While Skyra finishes on GPU 1, extract 100k-2.2K features on GPU 0!
            if not args.skip_2k:
                subprocess.run(
                    [
                        TRAIN_PY, "-Bu", str(ROOT / "eval_genvideo_v7.py"),
                        "--worker-v5",
                        "--manifest", str(all_100k_manifest_p),
                        "--feat-dir", str(FEAT_100K_DIR),
                        "--scores-jsonl", str(OUT_DIR / "v5_l2_100k_2200.jsonl"),
                    ],
                    env=e0,
                    check=True,
                )
            rc1 = p_sky.wait()
            if rc1 != 0:
                raise RuntimeError(f"Skyra-RL GenVideo worker failed: rc={rc1}")
        else:
            e0 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0])
            subprocess.run(
                [
                    TRAIN_PY, "-Bu", str(ROOT / "eval_genvideo_v7.py"),
                    "--worker-v5",
                    "--manifest", str(val_manifest_p),
                    "--feat-dir", str(FEAT_VAL_DIR),
                    "--scores-jsonl", str(v5_val_jsonl),
                ],
                env=e0,
                check=True,
            )
            subprocess.run(
                [
                    SKYRA_PY, "-Bu", str(ROOT / "score_skyra_genvideo.py"),
                    "--manifest", str(val_manifest_p),
                    "--shard-id", "0", "--num-shards", "1", "--tag", "val",
                ],
                env=e0,
                check=True,
            )
            if not args.skip_2k:
                subprocess.run(
                    [
                        TRAIN_PY, "-Bu", str(ROOT / "eval_genvideo_v7.py"),
                        "--worker-v5",
                        "--manifest", str(all_100k_manifest_p),
                        "--feat-dir", str(FEAT_100K_DIR),
                        "--scores-jsonl", str(OUT_DIR / "v5_l2_100k_2200.jsonl"),
                    ],
                    env=e0,
                    check=True,
                )

        v5_rows = [json.loads(l) for l in v5_val_jsonl.read_text().splitlines() if l.strip()]
        sky_rows = [json.loads(l) for l in sky_val_jsonl.read_text().splitlines() if l.strip()]

        zeroshot = eval_zeroshot_v7(val_rows, sky_rows, v5_rows, frozen)
        (OUT_DIR / "genvideo_v7_zeroshot_summary.json").write_text(json.dumps(zeroshot, indent=2))
        emit(
            "genvideo_v7_zeroshot_done",
            skyra_acc=zeroshot["Skyra_RL_answer"]["avg_acc"],
            skyra_f1=zeroshot["Skyra_RL_answer"]["avg_f1"],
            v5_acc=zeroshot["v5_l2_zeroshot"]["avg_acc"],
            v5_f1=zeroshot["v5_l2_zeroshot"]["avg_f1"],
            hyb_acc=zeroshot["DevCal_v5_l2_HybridOR"]["avg_acc"],
            hyb_f1=zeroshot["DevCal_v5_l2_HybridOR"]["avg_f1"],
            sor_acc=zeroshot["DevCal_v5_l2_soft_or"]["avg_acc"],
            sor_f1=zeroshot["DevCal_v5_l2_soft_or"]["avg_f1"],
        )

        full = {"zeroshot": zeroshot}
        if not args.skip_2k:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
            adapted = train_and_eval_2k_adapter(val_rows, sky_rows, frozen)
            full["adapted_2k"] = adapted
            emit(
                "genvideo_v7_adapted2k_done",
                v5_2k_acc=adapted["v5_l2_GenVideo2k_devcal"]["avg_acc"],
                v5_2k_f1=adapted["v5_l2_GenVideo2k_devcal"]["avg_f1"],
                hyb_2k_acc=adapted["v7_GenVideo2k_HybridOR"]["avg_acc"],
                hyb_2k_f1=adapted["v7_GenVideo2k_HybridOR"]["avg_f1"],
            )

        (OUT_DIR / "genvideo_v7_full_summary.json").write_text(json.dumps(full, indent=2))
        emit("genvideo_v7_complete")
    finally:
        release_locks(locks)


if __name__ == "__main__":
    main()
