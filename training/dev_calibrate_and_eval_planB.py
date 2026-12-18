"""Strict D-dev Calibration & ViF-Bench Evaluation for Simplified DualDet (Plan B, 0 Extra Params).

Computes validation-only calibration constants (m_sky, sp_sky, sp_base) on D-dev (480 clips, 240 pairs;
zero normalized video-ID overlap with CN-TF training or ViF-Bench, aside from three solid-white blank
CogVideoX1.5 clips whose exclusion shifts semantic scalars by <0.016 and temporal scale by <1e-5;
upstream Skyra-RL training overlap cannot be independently verified). Evaluates parameter-free Hybrid-OR
(and Linear/EqualSum/MaxOR ablations) on all 2,983 aligned ViF-Bench pairs (3,160 clips, 19 subsets)
aligned by composite key (label, generator, norm_id) at fixed threshold > 0.0.
Expected Hybrid-OR: 95.38% Acc / 95.19% R / 95.58% Spec / 95.19% F1 / 98.09% AUROC.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_metrics as em

V3_DIR = Path("/data/dualdet/new/skyra_tsr_v3_20261126")
V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")
V7_DIR = Path("/data/dualdet/new/skyra_v7_20261202")


def compute_dev_calibration():
    dev_rows = json.loads((V4_DIR / "dev_v4.json").read_text(encoding="utf-8"))
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=np.float64)

    dev_sky = [json.loads(l) for l in (V7_DIR / "dev_skyra_rl_rescored.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    s_sky_dev = np.array([r["score"] for r in dev_sky], dtype=np.float64)
    m0_sky = float(np.median(s_sky_dev[y_dev == 0]))
    m1_sky = float(np.median(s_sky_dev[y_dev == 1]))
    m_sky = 0.5 * (m0_sky + m1_sky)
    sp_sky = max(1e-6, 0.5 * (m1_sky - m0_sky))

    shards = sorted((V5_DIR / "cache_lambda2").glob("dev_shard_*.pt"))
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in shards]
    s_base_dev = torch.cat([p["s_base"] for p in parts]).numpy().astype(np.float64)
    sp_base = max(1e-6, 0.5 * (float(np.median(s_base_dev[y_dev == 1])) - float(np.median(s_base_dev[y_dev == 0]))))

    z1_dev = (s_sky_dev - m_sky) / sp_sky
    z2_dev = s_base_dev / sp_base
    return m_sky, sp_sky, sp_base, z1_dev, z2_dev, y_dev


def fit_linear_dev(z1_dev, z2_dev, y_dev):
    torch.manual_seed(42)
    X = torch.tensor(np.stack([z1_dev, z2_dev], axis=1), dtype=torch.float32)
    yt = torch.tensor(y_dev, dtype=torch.float32)
    w = nn.Parameter(torch.tensor([1.0, 1.0]))
    b = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(1000):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, yt) + 0.01 * (w ** 2).sum()
        loss.backward()
        opt.step()
    return w.detach().numpy(), float(b.item())


def row_key(r: dict) -> tuple[int, str, str]:
    return (int(r["label"]), str(r.get("generator", "")), em.norm_id(r["video_id"]))


def eval_scores(keys, sky_map, scores):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for k, sc in zip(keys, scores):
            r = sky_map[k]
            tf.write(json.dumps({
                "video_id": r["video_id"],
                "generator": r["generator"],
                "label": int(r["label"]),
                "video_sha256": r["video_sha256"],
                "score": float(sc),
            }) + "\n")
        tpath = tf.name
    res = em.evaluate(em.load(tpath, thr=0.0))
    os.unlink(tpath)
    return res


def main():
    m_sky, sp_sky, sp_base, z1_dev, z2_dev, y_dev = compute_dev_calibration()
    print(f"[D-dev] m_sky={m_sky:.6f} sp_sky={sp_sky:.6f} sp_base={sp_base:.6f}")

    lin_w, lin_b = fit_linear_dev(z1_dev, z2_dev, y_dev)

    sky_rows = [json.loads(l) for l in (V3_DIR / "E0/predictions_rescored.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_rows = [json.loads(l) for l in (V5_DIR / "final_eval_lambda2_VoVa_Full_fp075/predictions_lambda2_Base.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(sky_rows) == len(base_rows) == 3160

    sky_map = {row_key(r): r for r in sky_rows}
    base_map = {row_key(r): r for r in base_rows}
    assert len(sky_map) == len(base_map) == 3160 and set(sky_map) == set(base_map)
    keys = [row_key(r) for r in sky_rows]

    z1 = np.array([(sky_map[k]["score"] - m_sky) / sp_sky for k in keys], dtype=np.float64)
    z2 = np.array([base_map[k]["score"] / sp_base for k in keys], dtype=np.float64)

    variants = {
        "CN_TDM_Base_Only": z2,
        "DualDet_Linear": lin_w[0] * z1 + lin_w[1] * z2 + lin_b,
        "DualDet_EqualSum": 0.5 * (z1 + z2),
        "DualDet_MaxOR": np.maximum(z1, z2),
        "DualDet_HybridOR": 0.5 * np.maximum(z1, z2) + 0.25 * (z1 + z2),
    }

    summary = {"m_sky": m_sky, "sp_sky": sp_sky, "sp_base": sp_base, "results": {}}
    for name, sc in variants.items():
        res = eval_scores(keys, sky_map, sc)
        pm = res["paired_macro"]
        summary["results"][name] = {k: round(pm[k] * 100.0, 2) for k in ("acc", "recall", "specificity", "f1", "auroc")}
        print(f"{name:18s}: Acc={pm['acc']*100:.2f} R={pm['recall']*100:.2f} Spec={pm['specificity']*100:.2f} F1={pm['f1']*100:.2f} AUROC={pm['auroc']*100:.2f}")

    out_p = V7_DIR / "planB_vifbench_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {out_p}")


if __name__ == "__main__":
    main()
