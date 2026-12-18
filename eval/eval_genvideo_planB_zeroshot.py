"""Strict Zero-Shot Plan B (lambda2_Base + Skyra-RL Hybrid-OR) evaluation on GenVideo-Val (9,302 clips).

Reproduces Table 4: 88.31% Mean Balanced Acc / 78.22% Mean Recall / 85.55% Mean Balanced F1 / 98.40% Real Spec
using strictly frozen ViF-CoT-4K models and D-dev calibration scalars (0% GenVideo training).
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

V7 = Path("/data/dualdet/new/skyra_v7_20261202")
GDIR = V7 / "genvideo"


def main():
    frozen = json.loads((V7 / "FROZEN_DECISION_v7_DEV.json").read_text(encoding="utf-8"))
    m_sky = frozen["skyra_dev_stats"]["mid"]
    sp_sky = frozen["skyra_dev_stats"]["span"]
    sp_base = 9.875000715255737  # Frozen on ViF-CoT-4K D-dev

    v5_rows = [json.loads(l) for l in (GDIR / "v5_l2_genvideo_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sky_rows = [json.loads(l) for l in (GDIR / "skyra_rl_val_rescored.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(v5_rows) == len(sky_rows) == 9302, f"Mismatch: v5={len(v5_rows)}, sky={len(sky_rows)}"

    def row_key(r: dict) -> tuple[int, str, str]:
        return (int(r["label"]), str(r["generator"]), str(r["video_id"]))

    v5_map = {row_key(r): r for r in v5_rows}
    sky_map = {row_key(r): r for r in sky_rows}
    assert len(v5_map) == len(sky_map) == 9302 and set(v5_map) == set(sky_map)
    keys = [row_key(r) for r in v5_rows]

    z1 = np.array([(sky_map[k]["score"] - m_sky) / sp_sky for k in keys], dtype=np.float64)
    z2 = np.array([v5_map[k]["s_base"] / sp_base for k in keys], dtype=np.float64)
    sky_verdict = np.array([1 if str(sky_map[k].get("answer", "")).strip().lower() == "fake" else 0 for k in keys])

    models = {
        "Skyra_RL_ZeroShot": sky_verdict,
        "CN_TDM_PlanB_ZeroShot": (z2 > 0.0).astype(int),
        "DualDet_EqualSum_ZeroShot": ((0.5 * (z1 + z2)) > 0.0).astype(int),
        "DualDet_MaxOR_ZeroShot": (np.maximum(z1, z2) > 0.0).astype(int),
        "DualDet_PlanB_HybridOR_ZeroShot": ((0.5 * np.maximum(z1, z2) + 0.25 * (z1 + z2)) > 0.0).astype(int),
    }

    labels = np.array([int(v5_map[k]["label"]) for k in keys])
    gens = [v5_map[k]["generator"] for k in keys]

    summary = {}
    for mname, preds in models.items():
        real_m = (labels == 0)
        spec = float(np.mean(preds[real_m] == 0)) * 100.0
        per_g = {}
        accs, recs, f1s = [], [], []
        by_g = defaultdict(list)
        for i, g in enumerate(gens):
            if labels[i] == 1:
                by_g[g].append(preds[i])
        for g in sorted(by_g):
            fp = np.array(by_g[g])
            rec = float(np.mean(fp == 1)) * 100.0
            tp = int(np.sum(fp == 1))
            fn = int(np.sum(fp == 0))
            bacc = 0.5 * (rec + spec)
            fp_bal = (1.0 - spec / 100.0) * len(fp)
            f1_bal = (2 * tp / (2 * tp + fp_bal + fn) * 100.0) if (2 * tp + fp_bal + fn) > 0 else 0.0
            per_g[g] = {"n": len(fp), "recall": round(rec, 2), "bal_acc": round(bacc, 2), "bal_f1": round(f1_bal, 2)}
            accs.append(bacc); recs.append(rec); f1s.append(f1_bal)
        micro_acc = float(np.mean(preds == labels)) * 100.0
        tp_all = int(np.sum((labels == 1) & (preds == 1)))
        fp_all = int(np.sum((labels == 0) & (preds == 1)))
        fn_all = int(np.sum((labels == 1) & (preds == 0)))
        micro_f1 = 2 * tp_all / (2 * tp_all + fp_all + fn_all) * 100.0
        summary[mname] = {
            "real_spec": round(spec, 2),
            "mean_bal_acc": round(float(np.mean(accs)), 2),
            "mean_recall": round(float(np.mean(recs)), 2),
            "mean_bal_f1": round(float(np.mean(f1s)), 2),
            "micro_acc": round(micro_acc, 2),
            "micro_f1": round(micro_f1, 2),
            "per_gen": per_g,
        }
        print(f"{mname:34s}: Spec={spec:5.2f}% MeanBalAcc={np.mean(accs):5.2f}% MeanR={np.mean(recs):5.2f}% MeanBalF1={np.mean(f1s):5.2f}% MicroF1={micro_f1:5.2f}%")

    out_p = GDIR / "genvideo_planB_zeroshot_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
