"""Table 3 Robustness Orchestrator (JPEG / Noise / Zoom) for Final Frozen v7 Model (DevCal_v5_l2_HybridOR & MaxOR).

Automatically waits for 1 or 2 idle GPUs -> runs Skyra-RL and v5_l2 (lambda2 + VoVa_Full_fp075)
on identical canon_io_v5 perturbations (jpeg / noise / zoom) -> applies exact frozen FROZEN_DECISION_v7_DEV.json
constants (0 test-set tuning) -> writes robustness_v7_summary.json and CSVs.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "robustness"
V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")
TRAIN_PY = "/data/dualdet/ai/deepvrm_video_v001/env_v001/bin/python"
SKYRA_PY = "/opt/conda/envs/skyra/bin/python"

sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, str(V5_DIR))
import eval_metrics as em


def emit(event: str, **kw):
    print(json.dumps({"event": event, **kw}, ensure_ascii=False), flush=True)


def wait_idle_gpu_indices(max_mib: int = 1500) -> list[str]:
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
            if common:
                return common[:2]
        emit("robust_v7_waiting_for_idle_gpu", max_mib=max_mib)
        time.sleep(30)


def run_v5_l2_worker(perturb: str):
    from canon_io_v5 import load_batch_parallel
    from pipeline_v5 import DualTowerScorer, get_canon_mode
    from vova_d3_adapter import VoVaDebiasedD3Adapter

    torch.set_num_threads(4)
    canon_mode = get_canon_mode()
    rows = json.loads((V4_DIR / "bench_v4.json").read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"v5_l2_{perturb}.jsonl"
    done = [json.loads(l) for l in out_p.read_text().splitlines() if l.strip()] if out_p.is_file() else []
    if len(done) == len(rows):
        emit("v5_l2_robust_cached", perturb=perturb, n=len(rows))
        return

    scorer = DualTowerScorer("lambda2")
    ck = torch.load(V5_DIR / "track_a_lambda2/VoVa_Full_fp075.pt", map_location="cuda", weights_only=True)
    kw = {k: v for k, v in ck["config"].items() if k not in ("shuffle", "fp_weight")}
    adapter = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **kw).cuda().eval()
    adapter.load_state_dict(ck["model"])

    todo = rows[len(done) :]
    with out_p.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), 8):
            sub = todo[i : i + 8]
            rgbs = load_batch_parallel(sub, canon_mode=canon_mode, perturb=perturb)
            for j, (r, rgb) in enumerate(zip(sub, rgbs)):
                s_base, vo_f, va_f = scorer.score_and_extract(rgb, fps=3.0, need_vo=True, need_va=True)
                with torch.inference_mode():
                    sc = float(adapter(vo_f.to("cuda", dtype=torch.float32), va_f.to("cuda", dtype=torch.float32), torch.tensor(s_base, device="cuda"))["s_final"].item())
                rec = {
                    "video_id": r["video_id"],
                    "generator": r["generator"],
                    "label": int(r["label"]),
                    "video_sha256": r["video_sha256"],
                    "score": round(sc, 6),
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                cur = len(done) + i + j + 1
                if cur % 160 == 0 or cur == len(rows):
                    emit("v5_l2_robust_progress", perturb=perturb, done=cur, total=len(rows))


def fuse_and_evaluate(perturb: str, frozen: dict) -> dict:
    m_sky = frozen["skyra_dev_stats"]["mid"]
    sp_sky = frozen["skyra_dev_stats"]["span"]
    sp_l2 = frozen["models"]["v5_l2"]["v5_dev_span"]
    sp_l0 = frozen["models"]["v5_l0"]["v5_dev_span"]

    sky_rows = [json.loads(l) for l in (OUT_DIR / f"skyra_rl_{perturb}_rescored.jsonl").read_text().splitlines() if l.strip()]
    l2_rows = [json.loads(l) for l in (OUT_DIR / f"v5_l2_{perturb}.jsonl").read_text().splitlines() if l.strip()]
    l0_path = V5_DIR / f"final_eval_lambda0_VoVa_Full_fp040/png_{perturb}.jsonl"
    l0_rows = [json.loads(l) for l in l0_path.read_text().splitlines() if l.strip()] if l0_path.is_file() else None

    assert len(sky_rows) == len(l2_rows) == 3160
    assert all(a["video_sha256"] == b["video_sha256"] for a, b in zip(sky_rows, l2_rows))

    # Evaluate Skyra-RL standalone (using answer verdict)
    sky_d = em.load(str(OUT_DIR / f"skyra_rl_{perturb}_rescored.jsonl"), thr=0.0)
    for r in sky_rows:
        b = em.norm_id(r["video_id"])
        pred = 1 if str(r.get("answer", "")).strip().lower() == "fake" else 0
        if int(r["label"]) == 0:
            sky_d["real"][b] = (float(r["score"]), pred)
        else:
            sky_d["fake"][r["generator"]][b] = (float(r["score"]), pred)
    sky_res = em.evaluate(sky_d)
    em.write(sky_res, str(OUT_DIR), f"SkyraRL_{perturb}")

    z_sky = (np.array([r["score"] for r in sky_rows], dtype=np.float64) - m_sky) / sp_sky
    z_l2 = np.array([r["score"] for r in l2_rows], dtype=np.float64) / sp_l2

    out = {"SkyraRL": sky_res["paired_macro"]}
    l2_res = em.evaluate(em.load(str(OUT_DIR / f"v5_l2_{perturb}.jsonl"), thr=0.0))
    em.write(l2_res, str(OUT_DIR), f"v5_l2_{perturb}")
    out["v5_l2"] = l2_res["paired_macro"]

    combos = {
        "DevCal_v5_l2_EqualSum": z_sky + z_l2,
        "DevCal_v5_l2_MaxOR": np.maximum(z_sky, z_l2),
        "DevCal_v5_l2_HybridOR": 0.5 * np.maximum(z_sky, z_l2) + 0.25 * (z_sky + z_l2),
    }
    if l0_rows is not None and len(l0_rows) == 3160:
        z_l0 = np.array([r["score"] for r in l0_rows], dtype=np.float64) / sp_l0
        combos["DevCal_v5_l0_MaxOR"] = np.maximum(z_sky, z_l0)
        combos["DevCal_v5_l0_HybridOR"] = 0.5 * np.maximum(z_sky, z_l0) + 0.25 * (z_sky + z_l0)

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
            ) + "\n"
        )
        res = em.evaluate(em.load(str(p), thr=0.0))
        em.write(res, str(OUT_DIR), f"{cname}_{perturb}")
        out[cname] = res["paired_macro"]
        pm = res["paired_macro"]
        emit("robust_v7_result", perturb=perturb, model=cname, acc=round(pm["acc"] * 100, 2), f1=round(pm["f1"] * 100, 2), auroc=round(pm["auroc"] * 100, 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-v5-l2", choices=["jpeg", "noise", "zoom"])
    args = ap.parse_args()

    if args.worker_v5_l2 is not None:
        run_v5_l2_worker(args.worker_v5_l2)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / "FROZEN_DECISION_v7_DEV.json").read_text())
    summary = json.loads((OUT_DIR / "robustness_v7_summary.json").read_text()) if (OUT_DIR / "robustness_v7_summary.json").is_file() else {}

    for perturb in ("jpeg", "zoom", "noise"):
        sky_done = (OUT_DIR / f"skyra_rl_{perturb}_rescored.jsonl").is_file() and len((OUT_DIR / f"skyra_rl_{perturb}_rescored.jsonl").read_text().splitlines()) == 3160
        l2_done = (OUT_DIR / f"v5_l2_{perturb}.jsonl").is_file() and len((OUT_DIR / f"v5_l2_{perturb}.jsonl").read_text().splitlines()) == 3160

        if not (sky_done and l2_done):
            gpus = wait_idle_gpu_indices()
            emit("robust_v7_acquired_gpus", perturb=perturb, gpus=gpus)
            env_sky = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpus[0],
                HF_HUB_OFFLINE="1",
                VLLM_CACHE_ROOT="/data/dualdet/new/skyra_tsr_v3_20261126/cache/vllm",
                TORCHINDUCTOR_CACHE_DIR="/data/dualdet/new/skyra_tsr_v3_20261126/cache/inductor",
            )
            env_l2 = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpus[1] if len(gpus) >= 2 else gpus[0],
                HF_HUB_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="4",
            )
            if len(gpus) >= 2 and (not sky_done) and (not l2_done):
                p1 = subprocess.Popen([SKYRA_PY, "-Bu", str(ROOT / "score_skyra_robust.py"), "--perturb", perturb], cwd=ROOT, env=env_sky)
                p2 = subprocess.Popen([TRAIN_PY, "-Bu", str(Path(__file__).resolve()), "--worker-v5-l2", perturb], cwd=ROOT, env=env_l2)
                c1, c2 = p1.wait(), p2.wait()
                if c1 != 0 or c2 != 0:
                    raise RuntimeError(f"Parallel robust eval failed for {perturb}: c1={c1}, c2={c2}")
            else:
                if not sky_done:
                    rc = subprocess.call([SKYRA_PY, "-Bu", str(ROOT / "score_skyra_robust.py"), "--perturb", perturb], cwd=ROOT, env=env_sky)
                    if rc != 0:
                        raise RuntimeError(f"Skyra robust failed for {perturb} rc={rc}")
                if not l2_done:
                    rc = subprocess.call([TRAIN_PY, "-Bu", str(Path(__file__).resolve()), "--worker-v5-l2", perturb], cwd=ROOT, env=env_l2)
                    if rc != 0:
                        raise RuntimeError(f"v5_l2 robust failed for {perturb} rc={rc}")

        summary[perturb] = fuse_and_evaluate(perturb, frozen)
        (OUT_DIR / "robustness_v7_summary.json").write_text(json.dumps(summary, indent=2))

    (OUT_DIR / "COMPLETE_ROBUST_v7.ok").write_text("done\n")
    emit("robust_v7_all_complete")


if __name__ == "__main__":
    main()
