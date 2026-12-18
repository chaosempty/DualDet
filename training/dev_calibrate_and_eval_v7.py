"""Strict Zero-Leakage D-dev Calibration & ViF-Bench Evaluation for Skyra-RL + v5 VoVa-D3.

Wait automatically for 1 idle GPU -> score Skyra-RL on D-dev (480 videos, 0 overlap with ViF-Bench) ->
fit centering / Linear / De-Morgan Soft-OR parameters STRICTLY on D-dev (0% ViF-Bench statistics or labels) ->
freeze FROZEN_DECISION_v7_DEV.json -> evaluate on ViF-Bench (3,160 videos, thr=0.0) + 2,000-iter bootstrap vs E0.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
V3_DIR = Path("/data/dualdet/new/skyra_tsr_v3_20261126")
V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")
SKYRA_PY = "/opt/conda/envs/skyra/bin/python"

sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, str(V5_DIR))
from vova_d3_adapter import VoVaDebiasedD3Adapter
import eval_metrics as em


def emit(event: str, **kw):
    print(json.dumps({"event": event, **kw}, ensure_ascii=False), flush=True)


def wait_one_idle_gpu(max_mib: int = 1500) -> str:
    def _scan():
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        res = {}
        for line in out.strip().splitlines():
            idx, uuid, mem, util = [x.strip() for x in line.split(",")]
            if int(mem) <= max_mib and int(util) <= 5:
                res[int(idx)] = uuid
        return res

    while True:
        c1 = _scan()
        if c1:
            time.sleep(5)
            c2 = _scan()
            common = sorted(set(c1) & set(c2))
            if common:
                return str(common[0])
        emit("v7_waiting_for_idle_gpu", max_mib=max_mib)
        time.sleep(30)


def load_v5_dev_scores(backbone: str, variant: str, dev_rows: list) -> np.ndarray:
    cache_dir = V5_DIR / f"cache_{backbone}"
    shards = sorted(cache_dir.glob("dev_shard_*.pt"))
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in shards]
    s_base = torch.cat([p["s_base"] for p in parts])
    vo_feat = torch.cat([p["vo_feat"] for p in parts])
    va_feat = torch.cat([p["va_feat"] for p in parts])
    shas = [v for p in parts for v in p["video_sha256"]]
    assert len(shas) == len(dev_rows)
    assert all(a == r["video_sha256"] for a, r in zip(shas, dev_rows)), "D-dev sha256 alignment mismatch!"

    ck = torch.load(V5_DIR / f"track_a_{backbone}/{variant}.pt", map_location="cpu", weights_only=True)
    kw = {k: v for k, v in ck["config"].items() if k not in ("shuffle", "fp_weight")}
    m = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **kw).eval()
    m.load_state_dict(ck["model"])
    out = []
    with torch.no_grad():
        for i in range(0, len(shas), 32):
            out.append(m(vo_feat[i : i + 32].float(), va_feat[i : i + 32].float(), s_base[i : i + 32].float())["s_final"].reshape(-1))
    return torch.cat(out).numpy().astype(np.float64)


def dev_class_stats(scores: np.ndarray, labels: np.ndarray):
    s0 = scores[labels == 0]
    s1 = scores[labels == 1]
    c0 = float(np.median(s0))
    c1 = float(np.median(s1))
    mid = 0.5 * (c0 + c1)
    span = max(1e-6, 0.5 * (c1 - c0))
    return mid, span, c0, c1


class TwoStreamHead(nn.Module):
    def __init__(self, mode: str = "linear"):
        super().__init__()
        self.mode = mode
        self.raw_w = nn.Parameter(torch.zeros(2))
        self.shift = nn.Parameter(torch.zeros(2))
        self.log_tau = nn.Parameter(torch.tensor(0.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softplus(self.raw_w) + 0.1
        z = x * w.unsqueeze(0) + self.shift.unsqueeze(0)
        if self.mode == "linear":
            return z.sum(dim=-1) - self.bias
        tau = F.softplus(self.log_tau) + 0.35
        return tau * torch.logsumexp(z / tau, dim=-1) - self.bias


def fit_dev_head(X: np.ndarray, y: np.ndarray, mode: str, fp_pen: float) -> TwoStreamHead:
    torch.manual_seed(42)
    h = TwoStreamHead(mode=mode)
    opt = torch.optim.AdamW(h.parameters(), lr=0.04, weight_decay=1e-3)
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    rmask = yt < 0.5
    for _ in range(500):
        opt.zero_grad()
        s = h(xt)
        loss = F.binary_cross_entropy_with_logits(s, yt) + fp_pen * F.softplus(s[rmask] + 0.5).mean()
        loss.backward()
        opt.step()
    h.eval()
    return h


def main():
    dev_rows = json.loads((V4_DIR / "dev_v4.json").read_text())
    dev_skyra_path = ROOT / "dev_skyra_rl_rescored.jsonl"

    # Step 1: Score Skyra-RL on D-dev if not cached
    if not (dev_skyra_path.is_file() and len(dev_skyra_path.read_text().splitlines()) == len(dev_rows)):
        gpu_uuid = wait_one_idle_gpu()
        emit("v7_acquired_gpu_for_dev", gpu=gpu_uuid)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu_uuid,
            HF_HUB_OFFLINE="1",
            VLLM_CACHE_ROOT=str(V3_DIR / "cache/vllm"),
            TORCHINDUCTOR_CACHE_DIR=str(V3_DIR / "cache/inductor"),
        )
        rc = subprocess.call([SKYRA_PY, "-Bu", str(ROOT / "score_skyra_dev.py")], cwd=ROOT, env=env)
        if rc != 0:
            raise RuntimeError(f"score_skyra_dev.py failed rc={rc}")

    # Step 2: Fit calibration parameters STRICTLY on D-dev (0% ViF-Bench exposure!)
    dev_skyra_recs = [json.loads(l) for l in dev_skyra_path.read_text().splitlines() if l.strip()]
    assert len(dev_skyra_recs) == len(dev_rows)
    assert all(a["video_sha256"] == b["video_sha256"] for a, b in zip(dev_skyra_recs, dev_rows))
    s_sky_dev = np.array([r["score"] for r in dev_skyra_recs], dtype=np.float64)
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=np.float64)
    m_sky, sp_sky, c0_sky, c1_sky = dev_class_stats(s_sky_dev, y_dev)
    z_sky_dev = (s_sky_dev - m_sky) / sp_sky

    v5_specs = [
        ("v5_l0", "lambda0", "VoVa_Full_fp040", V5_DIR / "final_eval_lambda0_VoVa_Full_fp040/predictions_png.jsonl"),
        ("v5_l2", "lambda2", "VoVa_Full_fp075", V5_DIR / "final_eval_lambda2_VoVa_Full_fp075/predictions_png.jsonl"),
    ]

    # Load E0_RL baseline properly (using generated answer verdict, matching 91.41% Acc / 89.86% F1)
    e0_rows = [json.loads(l) for l in (V3_DIR / "E0/predictions_rescored.jsonl").read_text().splitlines() if l.strip()]
    e0_d = em.load(str(V3_DIR / "E0/predictions_rescored.jsonl"), thr=0.0)
    for r in e0_rows:
        b = em.norm_id(r["video_id"])
        pred = 1 if str(r.get("answer", "")).strip().lower() == "fake" else 0
        if int(r["label"]) == 0:
            e0_d["real"][b] = (float(r["score"]), pred)
        else:
            e0_d["fake"][r["generator"]][b] = (float(r["score"]), pred)
    s_sky_bench = np.array([r["score"] for r in e0_rows], dtype=np.float64)
    z_sky_bench = (s_sky_bench - m_sky) / sp_sky

    dev_frozen = {
        "skyra_dev_stats": {"mid": m_sky, "span": sp_sky, "real_median": c0_sky, "fake_median": c1_sky},
        "models": {},
    }
    bench_summary = {}

    for tag, bb, var, bench_v5_path in v5_specs:
        s_v5_dev = load_v5_dev_scores(bb, var, dev_rows)
        _, sp_v5, c0_v5, c1_v5 = dev_class_stats(s_v5_dev, y_dev)
        z_v5_dev = s_v5_dev / sp_v5  # v5 is already zero-centered (thr=0.0)

        v5_bench_rows = [json.loads(l) for l in bench_v5_path.read_text().splitlines() if l.strip()]
        assert all(a["video_sha256"] == b["video_sha256"] for a, b in zip(e0_rows, v5_bench_rows))
        z_v5_bench = np.array([r["score"] for r in v5_bench_rows], dtype=np.float64) / sp_v5

        X_dev = np.column_stack([z_sky_dev, z_v5_dev]).astype(np.float32)
        X_bench = np.column_stack([z_sky_bench, z_v5_bench]).astype(np.float32)

        dev_frozen["models"][tag] = {"v5_dev_span": sp_v5, "v5_real_median": c0_v5, "v5_fake_median": c1_v5}

        # Strictly D-dev-frozen fusion methods (0% ViF-Bench statistics or tuning!)
        methods = {
            f"DevCal_{tag}_EqualSum": z_sky_bench + z_v5_bench,
            f"DevCal_{tag}_MaxOR": np.maximum(z_sky_bench, z_v5_bench),
            f"DevCal_{tag}_HybridOR": 0.5 * np.maximum(z_sky_bench, z_v5_bench) + 0.25 * (z_sky_bench + z_v5_bench),
        }
        for mode in ("linear", "soft_or"):
            hd = fit_dev_head(X_dev, y_dev, mode=mode, fp_pen=0.45)
            with torch.no_grad():
                methods[f"DevCal_{tag}_{mode}"] = hd(torch.tensor(X_bench)).numpy().astype(np.float64)

        for mname, sc_b in methods.items():
            out_p = ROOT / f"{mname}.jsonl"
            out_p.write_text(
                "\n".join(
                    json.dumps({
                        "video_id": r["video_id"],
                        "generator": r["generator"],
                        "label": int(r["label"]),
                        "video_sha256": r["video_sha256"],
                        "score": round(float(v), 6),
                    })
                    for r, v in zip(e0_rows, sc_b)
                ) + "\n"
            )
            d = em.load(str(out_p), thr=0.0)
            res = em.evaluate(d)
            pm = res["paired_macro"]
            em.write(res, str(ROOT), mname)
            ci = em.bootstrap(d, e0_d, n=2000, seed=42)
            (ROOT / f"{mname}_vs_Skyra_E0_bootstrap.json").write_text(json.dumps(ci, indent=2))
            bench_summary[mname] = {
                "paired_macro": pm,
                "vs_E0_acc": ci["acc"],
                "vs_E0_f1": ci["f1"],
                "vs_E0_auroc": ci["auroc"],
            }
            emit(
                "v7_devcal_result",
                model=mname,
                acc=round(pm["acc"] * 100, 2),
                f1=round(pm["f1"] * 100, 2),
                rec=round(pm["recall"] * 100, 2),
                spec=round(pm["specificity"] * 100, 2),
                auroc=round(pm["auroc"] * 100, 2),
                d_acc=round(ci["acc"]["diff"] * 100, 2),
                d_f1=round(ci["f1"]["diff"] * 100, 2),
            )

    (ROOT / "FROZEN_DECISION_v7_DEV.json").write_text(json.dumps(dev_frozen, indent=2))
    (ROOT / "v7_dev_calibrated_summary.json").write_text(json.dumps(bench_summary, indent=2))
    (ROOT / "COMPLETE_v7_DEV.ok").write_text("done\n")
    emit("v7_dev_calibration_complete")


if __name__ == "__main__":
    main()
