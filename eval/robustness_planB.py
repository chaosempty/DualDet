"""Table 3 Robustness (JPEG / Zoom / Noise) for Simplified DualDet (Plan B, 0 Extra Params).

Reuses cached Skyra-RL robustness predictions; evaluates lambda2_Base (need_vo=False, need_va=False)
under identical H.264-canonicalized perturbations and applies strictly D-dev frozen calibration.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import eval_metrics as em
from canon_io_v5 import load_batch_parallel
from pipeline_v5 import DualTowerScorer, get_canon_mode

ROOT = Path("/data/dualdet/new/skyra_v7_20261202")
OUT_DIR = ROOT / "robustness"
V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")


def emit(event: str, **kw):
    print(json.dumps({"event": event, **kw}, ensure_ascii=False), flush=True)


def compute_dev_span_base() -> float:
    dev_rows = json.loads((V4_DIR / "dev_v4.json").read_text(encoding="utf-8"))
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=np.float64)
    shards = sorted((V5_DIR / "cache_lambda2").glob("dev_shard_*.pt"))
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in shards]
    dev_s_base = torch.cat([p["s_base"] for p in parts]).numpy().astype(np.float64)
    return max(1e-6, 0.5 * (float(np.median(dev_s_base[y_dev == 1])) - float(np.median(dev_s_base[y_dev == 0]))))


def run_base_perturb(scorer: DualTowerScorer, canon_mode: str, rows: list, perturb: str):
    out_p = OUT_DIR / f"lambda2_base_{perturb}.jsonl"
    done = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()] if out_p.is_file() else []
    if len(done) == len(rows):
        emit("planB_robust_cached", perturb=perturb, n=len(rows))
        return
    todo = rows[len(done):]
    t0 = time.time()
    with out_p.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), 8):
            sub = todo[i : i + 8]
            rgbs = load_batch_parallel(sub, canon_mode=canon_mode, perturb=perturb)
            for j, (r, rgb) in enumerate(zip(sub, rgbs)):
                s_base, _, _ = scorer.score_and_extract(rgb, fps=3.0, need_vo=False, need_va=False)
                rec = {
                    "video_id": r["video_id"],
                    "generator": r["generator"],
                    "label": int(r["label"]),
                    "video_sha256": r["video_sha256"],
                    "score": round(float(s_base), 6),
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                cur = len(done) + i + j + 1
                if cur % 160 == 0 or cur == len(rows):
                    dt = time.time() - t0
                    rate = (i + j + 1) / max(dt, 1e-3)
                    eta_m = (len(rows) - cur) / max(rate, 1e-3) / 60.0
                    emit("planB_robust_progress", perturb=perturb, done=cur, total=len(rows), rate_vps=round(rate, 2), eta_min=round(eta_m, 1))


def fuse_and_eval(perturb: str, m_sky: float, sp_sky: float, sp_base: float) -> dict:
    sky_rows = [json.loads(l) for l in (OUT_DIR / f"skyra_rl_{perturb}_rescored.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_rows = [json.loads(l) for l in (OUT_DIR / f"lambda2_base_{perturb}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(sky_rows) == len(base_rows) == 3160
    assert all(a["video_sha256"] == b["video_sha256"] for a, b in zip(sky_rows, base_rows))

    z_sky = (np.array([r["score"] for r in sky_rows], dtype=np.float64) - m_sky) / sp_sky
    z_base = np.array([r["score"] for r in base_rows], dtype=np.float64) / sp_base

    base_res = em.evaluate(em.load(str(OUT_DIR / f"lambda2_base_{perturb}.jsonl"), thr=0.0))
    em.write(base_res, str(OUT_DIR), f"PlanB_Base_{perturb}")
    out = {"lambda2_Base": base_res["paired_macro"]}

    combos = {
        "PlanB_EqualSum": z_sky + z_base,
        "PlanB_MaxOR": np.maximum(z_sky, z_base),
        "PlanB_HybridOR": 0.5 * np.maximum(z_sky, z_base) + 0.25 * (z_sky + z_base),
    }
    for cname, sc in combos.items():
        p = OUT_DIR / f"{cname}_{perturb}.jsonl"
        p.write_text(
            "\n".join(
                json.dumps({
                    "video_id": r["video_id"],
                    "generator": r["generator"],
                    "label": int(r["label"]),
                    "video_sha256": r["video_sha256"],
                    "score": round(float(v), 6),
                })
                for r, v in zip(sky_rows, sc)
            ) + "\n",
            encoding="utf-8",
        )
        res = em.evaluate(em.load(str(p), thr=0.0))
        em.write(res, str(OUT_DIR), f"{cname}_{perturb}")
        out[cname] = res["paired_macro"]
    return out


def main():
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / "FROZEN_DECISION_v7_DEV.json").read_text(encoding="utf-8"))
    m_sky = frozen["skyra_dev_stats"]["mid"]
    sp_sky = frozen["skyra_dev_stats"]["span"]
    sp_base = compute_dev_span_base()
    emit("planB_robust_start", m_sky=m_sky, sp_sky=sp_sky, sp_base=sp_base, cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES", ""))

    canon_mode = get_canon_mode()
    rows = json.loads((V4_DIR / "bench_v4.json").read_text(encoding="utf-8"))
    scorer = DualTowerScorer("lambda2")

    summary = {"sp_base": sp_base, "perturbs": {}}
    for perturb in ["jpeg", "zoom", "noise"]:
        run_base_perturb(scorer, canon_mode, rows, perturb)
        summary["perturbs"][perturb] = fuse_and_eval(perturb, m_sky, sp_sky, sp_base)

    (OUT_DIR / "planB_robustness_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "COMPLETE_ROBUST_PLANB.ok").write_text("ok\n", encoding="utf-8")
    emit("planB_robust_complete")


if __name__ == "__main__":
    main()
