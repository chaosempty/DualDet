"""Protocol Audit & 2x2 Branch-Input Regime Ablation for DualDet (ICME 2027 Revision).

Implements all server-side verification and minimal-compute 2x2 experiments from
`DualDet_ICME2027_六页修改方案.md`:

  1. `--mode audit` (CPU-only):
       - Verifies D-dev overlap against train_v4.json, bench_v4.json (and optional Skyra train list).
       - Audits ViF-Bench sample units: unique real videos (by source), unique fakes, valid pairs,
         real-video reuse counts, and per-subset pair counts.
       - Audits GenVideo-Val per-generator gains (DualDet vs CN-TF & Skyra-RL*), leave-one-generator-out
         sensitivity, and shared-real paired bootstrap 95% CIs (resampling the 1,000 shared reals once
         per replicate across all 10 generators).
  2. `--mode score_missing` (GPU):
       - Reuses existing cached scores where consistent, and computes only missing `(branch, input)`
         combinations (`cntf` on Raw PNG or `skyra` on H.264 yuv420p) on D-dev / ViF-Bench / GenVideo-Val.
  3. `--mode eval_2x2` (CPU-only):
       - Calibrates each `(branch, input)` combination strictly on D-dev using Eq. (5)
         (semantic centered + scaled; temporal scaled only; flags inverted/near-zero span).
       - Evaluates Configurations A (Raw/Raw), B (H.264/H.264), C (H.264/Raw), D (Raw/H.264)
         under fixed Hybrid-OR (gamma=0.5, threshold=0.0).
       - Computes pre-specified paired differences (D-A, D-B, D-C) with 95% bootstrap CIs and prints
         ready-to-paste LaTeX rows for Table 4.

Example usage on GPU server:
  # Step 1: Run CPU protocol audit immediately
  python eval/eval_2x2_and_audit.py --mode audit --out-dir /data/dualdet/new/icme2027_2x2

  # Step 2: Score missing CN-TF (Raw) on D-dev and ViF-Bench (train_py env)
  python eval/eval_2x2_and_audit.py --mode score_missing --branch cntf --input raw --split dev --out-dir /data/dualdet/new/icme2027_2x2
  python eval/eval_2x2_and_audit.py --mode score_missing --branch cntf --input raw --split vif --out-dir /data/dualdet/new/icme2027_2x2

  # Step 3: Score missing Skyra-RL (H.264) on D-dev and ViF-Bench (skyra_py env)
  python eval/eval_2x2_and_audit.py --mode score_missing --branch skyra --input h264 --split dev --out-dir /data/dualdet/new/icme2027_2x2
  python eval/eval_2x2_and_audit.py --mode score_missing --branch skyra --input h264 --split vif --out-dir /data/dualdet/new/icme2027_2x2

  # Step 4: Offline 2x2 calibration, paired bootstrap CIs, and Table 4 LaTeX output
  python eval/eval_2x2_and_audit.py --mode eval_2x2 --split vif --out-dir /data/dualdet/new/icme2027_2x2
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: E402,F401

import argparse
from collections import Counter, defaultdict
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from textwrap import dedent
import time

import numpy as np

from _bootstrap import CODE_ROOT, load_paths
import eval_metrics as em


MODE_TO_CANON = {
    "raw": "none",
    "h264": "dup5_crf23",
}


def load_json_or_jsonl(path: Path) -> list[dict]:
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        return []
    if txt.startswith("["):
        return json.loads(txt)
    return [json.loads(line) for line in txt.splitlines() if line.strip()]


def row_key(r: dict) -> str:
    if r.get("video_id") is not None and r.get("label") is not None:
        return f"{int(r['label'])}|{r.get('generator', '')}|{em.norm_id(r['video_id'])}"
    return str(r.get("video_sha256") or r.get("uid") or "")


def extract_score(r: dict) -> float:
    for k in ("s_sem", "s_temp", "s_base", "score"):
        if k in r and r[k] is not None:
            v = float(r[k])
            if math.isfinite(v):
                return v
    return float("nan")


# ---------------------------------------------------------------------------
# 1. Protocol Verification Audit (Section 2 & Section 5 of revision plan)
# ---------------------------------------------------------------------------
def audit_dev_overlap(train_path: Path, dev_path: Path, bench_path: Path, skyra_train_path: Path = None) -> dict:
    train_rows = load_json_or_jsonl(train_path)
    dev_rows = load_json_or_jsonl(dev_path)
    bench_rows = load_json_or_jsonl(bench_path)

    def id_sets(rows):
        shas = {r["video_sha256"] for r in rows if r.get("video_sha256")}
        nids = {em.norm_id(r["video_id"]) for r in rows if r.get("video_id")}
        return shas, nids

    tr_sha, tr_nid = id_sets(train_rows)
    dv_sha, dv_nid = id_sets(dev_rows)
    bn_sha, bn_nid = id_sets(bench_rows)

    report = {
        "counts": {"train": len(train_rows), "dev": len(dev_rows), "bench": len(bench_rows)},
        "dev_vs_cntf_train": {
            "sha256_overlap": len(dv_sha & tr_sha),
            "norm_video_id_overlap": len(dv_nid & tr_nid),
            "sample_norm_id_overlaps": sorted(dv_nid & tr_nid)[:10],
        },
        "dev_vs_vif_bench": {
            "sha256_overlap": len(dv_sha & bn_sha),
            "norm_video_id_overlap": len(dv_nid & bn_nid),
            "sample_norm_id_overlaps": sorted(dv_nid & bn_nid)[:10],
        },
        "skyra_upstream_train": "not_provided (pass --skyra-train-manifest to verify)",
    }
    if skyra_train_path is not None and skyra_train_path.is_file():
        sk_rows = load_json_or_jsonl(skyra_train_path)
        sk_sha, sk_nid = id_sets(sk_rows)
        report["skyra_upstream_train"] = {
            "n_rows": len(sk_rows),
            "sha256_overlap_with_dev": len(dv_sha & sk_sha),
            "norm_video_id_overlap_with_dev": len(dv_nid & sk_nid),
            "sha256_overlap_with_bench": len(bn_sha & sk_sha),
            "norm_video_id_overlap_with_bench": len(bn_nid & sk_nid),
        }
    return report


def audit_vifbench_units(bench_path: Path) -> dict:
    rows = load_json_or_jsonl(bench_path)
    reals = {}
    fakes_by_gen = defaultdict(dict)
    duplicate_real_ids = 0
    duplicate_fake_ids = 0

    for r in rows:
        lab = int(r["label"])
        nid = em.norm_id(r["video_id"])
        if lab == 0:
            if nid in reals:
                duplicate_real_ids += 1
            reals[nid] = r
        else:
            gen = r.get("generator", "unknown")
            if nid in fakes_by_gen[gen]:
                duplicate_fake_ids += 1
            fakes_by_gen[gen][nid] = r

    real_by_source = Counter(em.real_source(nid) for nid in reals)
    real_reuse = Counter()
    per_subset_pairs = {}
    unpaired_fakes = 0

    for gen in [g for g in em.ORDER if g in fakes_by_gen] + sorted(set(fakes_by_gen) - set(em.ORDER)):
        n_total = len(fakes_by_gen[gen])
        n_paired = 0
        for nid in fakes_by_gen[gen]:
            if nid in reals:
                n_paired += 1
                real_reuse[nid] += 1
            else:
                unpaired_fakes += 1
        per_subset_pairs[gen] = {"n_fake": n_total, "n_paired": n_paired}

    reuse_counts = list(real_reuse.values())
    return {
        "total_manifest_rows": len(rows),
        "unique_real_videos": len(reals),
        "unique_real_by_source": dict(real_by_source),
        "duplicate_real_ids": duplicate_real_ids,
        "total_fake_videos": sum(len(v) for v in fakes_by_gen.values()),
        "duplicate_fake_ids_within_gen": duplicate_fake_ids,
        "total_valid_pairs": sum(v["n_paired"] for v in per_subset_pairs.values()),
        "unpaired_fakes": unpaired_fakes,
        "real_reuse_stats": {
            "min": int(min(reuse_counts)) if reuse_counts else 0,
            "median": float(np.median(reuse_counts)) if reuse_counts else 0.0,
            "max": int(max(reuse_counts)) if reuse_counts else 0,
            "unused_reals": len(reals) - len(real_reuse),
        },
        "per_subset_pairs": per_subset_pairs,
    }


def _genvideo_macro_metrics(preds: np.ndarray, real_idx: np.ndarray, gen_to_idx: dict[str, np.ndarray]):
    spec = float(np.mean(preds[real_idx] == 0)) * 100.0
    fpr = 1.0 - spec / 100.0
    per_g = {}
    baccs, recs, f1s = [], [], []
    for g, idxs in gen_to_idx.items():
        fp = preds[idxs]
        rec = float(np.mean(fp == 1)) * 100.0
        bacc = 0.5 * (rec + spec)
        r01 = rec / 100.0
        f1 = (2.0 * r01 / (1.0 + r01 + fpr)) * 100.0 if (1.0 + r01 + fpr) > 0 else 0.0
        per_g[g] = {"n": int(len(idxs)), "recall": round(rec, 2), "bal_acc": round(bacc, 2), "bal_f1": round(f1, 2)}
        baccs.append(bacc)
        recs.append(rec)
        f1s.append(f1)
    return {
        "real_spec": round(spec, 2),
        "macro_bal_acc": round(float(np.mean(baccs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "macro_bal_f1": round(float(np.mean(f1s)), 4),
        "per_gen": per_g,
    }


def audit_genvideo_shared_real_bootstrap(
    v5_jsonl: Path,
    sky_jsonl: Path,
    frozen_json: Path,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    frozen = json.loads(frozen_json.read_text(encoding="utf-8"))
    m_sky = float(frozen["skyra_dev_stats"]["mid"])
    sp_sky = float(frozen["skyra_dev_stats"]["span"])
    sp_base = float(frozen["models"]["lambda2_base"]["v5_dev_span"])

    v5_rows = load_json_or_jsonl(v5_jsonl)
    sky_rows = load_json_or_jsonl(sky_jsonl)
    v5_map = {row_key(r): r for r in v5_rows}
    sky_map = {row_key(r): r for r in sky_rows}
    keys = [row_key(r) for r in v5_rows if row_key(r) in sky_map]

    labels = np.array([int(v5_map[k]["label"]) for k in keys], dtype=np.int64)
    gens = [v5_map[k]["generator"] for k in keys]
    z1 = np.array([(float(sky_map[k]["score"]) - m_sky) / sp_sky for k in keys], dtype=np.float64)
    z2 = np.array([float(v5_map[k]["s_base"]) / sp_base for k in keys], dtype=np.float64)

    pred_sky = np.array([1 if str(sky_map[k].get("answer", "")).strip().lower() == "fake" else 0 for k in keys], dtype=np.int64)
    pred_cntf = (z2 > 0.0).astype(np.int64)
    pred_dual = ((0.5 * np.maximum(z1, z2) + 0.25 * (z1 + z2)) > 0.0).astype(np.int64)

    real_idx = np.where(labels == 0)[0]
    gen_to_idx = {}
    for g in sorted({gens[i] for i in range(len(keys)) if labels[i] == 1}):
        gen_to_idx[g] = np.array([i for i in range(len(keys)) if labels[i] == 1 and gens[i] == g], dtype=np.int64)

    m_sky_res = _genvideo_macro_metrics(pred_sky, real_idx, gen_to_idx)
    m_cntf_res = _genvideo_macro_metrics(pred_cntf, real_idx, gen_to_idx)
    m_dual_res = _genvideo_macro_metrics(pred_dual, real_idx, gen_to_idx)

    # Per-generator delta & leave-one-generator-out sensitivity (DualDet - CN-TF)
    per_gen_diff = {}
    n_ba_up = n_ba_down = n_ba_tie = 0
    n_r_up = n_r_down = n_r_tie = 0
    for g in gen_to_idx:
        dr = m_dual_res["per_gen"][g]["recall"] - m_cntf_res["per_gen"][g]["recall"]
        dba = m_dual_res["per_gen"][g]["bal_acc"] - m_cntf_res["per_gen"][g]["bal_acc"]
        per_gen_diff[g] = {"d_recall": round(dr, 2), "d_bal_acc": round(dba, 2)}
        if dba > 1e-9:
            n_ba_up += 1
        elif dba < -1e-9:
            n_ba_down += 1
        else:
            n_ba_tie += 1
        if dr > 1e-9:
            n_r_up += 1
        elif dr < -1e-9:
            n_r_down += 1
        else:
            n_r_tie += 1

    loo = {}
    for drop_g in gen_to_idx:
        kept = {g: idxs for g, idxs in gen_to_idx.items() if g != drop_g}
        c_sub = _genvideo_macro_metrics(pred_cntf, real_idx, kept)
        d_sub = _genvideo_macro_metrics(pred_dual, real_idx, kept)
        loo[drop_g] = {
            "d_macro_bal_acc": round(d_sub["macro_bal_acc"] - c_sub["macro_bal_acc"], 2),
            "d_macro_recall": round(d_sub["macro_recall"] - c_sub["macro_recall"], 2),
            "d_macro_bal_f1": round(d_sub["macro_bal_f1"] - c_sub["macro_bal_f1"], 2),
        }

    # Shared-real bootstrap: draw 1,000 real clips ONCE per replicate, reused across all 10 generators
    rng = np.random.default_rng(seed)
    diffs = defaultdict(list)
    n_real = len(real_idx)
    gen_names = list(gen_to_idx.keys())

    for _ in range(n_boot):
        r_draw = real_idx[rng.integers(0, n_real, size=n_real)]
        f_draws = {g: gen_to_idx[g][rng.integers(0, len(gen_to_idx[g]), size=len(gen_to_idx[g]))] for g in gen_names}

        def _eval_draw(p):
            sp = float(np.mean(p[r_draw] == 0)) * 100.0
            fp_rate = 1.0 - sp / 100.0
            rs = [float(np.mean(p[f_draws[g]] == 1)) * 100.0 for g in gen_names]
            bas = [0.5 * (r + sp) for r in rs]
            f1s = [200.0 * (r / 100.0) / (1.0 + r / 100.0 + fp_rate) for r in rs]
            return float(np.mean(bas)), float(np.mean(rs)), float(np.mean(f1s))

        d_ba, d_r, d_f1 = _eval_draw(pred_dual)
        c_ba, c_r, c_f1 = _eval_draw(pred_cntf)
        s_ba, s_r, s_f1 = _eval_draw(pred_sky)
        diffs["dual_minus_cntf_bal_acc"].append(d_ba - c_ba)
        diffs["dual_minus_cntf_recall"].append(d_r - c_r)
        diffs["dual_minus_cntf_bal_f1"].append(d_f1 - c_f1)
        diffs["dual_minus_skyra_bal_acc"].append(d_ba - s_ba)

    ci = {
        k: {
            "point_mean": round(float(np.mean(v)), 2),
            "ci95_lo": round(float(np.percentile(v, 2.5)), 2),
            "ci95_hi": round(float(np.percentile(v, 97.5)), 2),
        }
        for k, v in diffs.items()
    }

    return {
        "n_aligned": len(keys),
        "n_real": int(n_real),
        "skyra": m_sky_res,
        "cntf": m_cntf_res,
        "dualdet": m_dual_res,
        "dual_minus_cntf_per_gen": per_gen_diff,
        "generator_win_loss": {
            "bal_acc": {"improved": n_ba_up, "dropped": n_ba_down, "tied": n_ba_tie},
            "recall": {"improved": n_r_up, "dropped": n_r_down, "tied": n_r_tie},
        },
        "leave_one_generator_out": loo,
        "shared_real_bootstrap_ci": ci,
    }


# ---------------------------------------------------------------------------
# 2. Minimal-Compute Missing Score Runner (Section 3.2)
# ---------------------------------------------------------------------------
def _resolve_manifest(split: str, paths: dict, genvideo_manifest: Path = None) -> list[dict]:
    if split == "dev":
        return load_json_or_jsonl(Path(paths["datasets"]["vif_dev_manifest"]))
    if split == "vif":
        return load_json_or_jsonl(Path(paths["datasets"]["vif_bench_manifest"]))
    if split == "genvideo":
        if genvideo_manifest is not None and genvideo_manifest.is_file():
            return load_json_or_jsonl(genvideo_manifest)
        from genvideo_io import build_genvideo_val_manifest
        return build_genvideo_val_manifest()
    raise ValueError(f"Unsupported split: {split}")


def _load_rgb_frames_for_split(row: dict, split: str, canon_mode: str):
    if "/data/dualdet/new/skyra_v5_20261201" not in sys.path and Path("/data/dualdet/new/skyra_v5_20261201").is_dir():
        sys.path.insert(0, "/data/dualdet/new/skyra_v5_20261201")
    if split in ("dev", "vif"):
        from canon_io_v5 import load_frames_v5
        return load_frames_v5(row, canon_mode=canon_mode), None
    from genvideo_io import decode_video_16f
    from canon_io_v5 import canonicalize_bgr_h264
    bgrs, times = decode_video_16f(row["video_path"])
    if canon_mode != "none":
        bgrs = canonicalize_bgr_h264(bgrs, mode=canon_mode)
    rgbs = [im[:, :, ::-1].copy() for im in bgrs]
    return rgbs, times


def score_cntf_branch(rows: list[dict], split: str, input_mode: str, out_path: Path, backbone: str = "lambda2"):
    import torch
    for extra in ("/data/dualdet/new/skyra_v5_20261201", "/data/dualdet/ai/deepvrm_video_v001"):
        if extra not in sys.path and Path(extra).is_dir():
            sys.path.insert(0, extra)
    from pipeline_v5 import DualTowerScorer

    torch.set_num_threads(4)
    canon_mode = MODE_TO_CANON[input_mode]
    scorer = DualTowerScorer(backbone)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.is_file():
        for rec in load_json_or_jsonl(out_path):
            done.add(row_key(rec))
    todo = [r for r in rows if row_key(r) not in done]
    print(json.dumps({"event": "score_cntf_start", "split": split, "input": input_mode, "todo": len(todo), "total": len(rows)}), flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for idx, r in enumerate(todo, 1):
            t0 = time.monotonic()
            rgbs, _ = _load_rgb_frames_for_split(r, split, canon_mode)
            s_temp = float(scorer.score_only(rgbs, fps=3.0))
            rec = {
                "video_sha256": row_key(r),
                "video_id": r["video_id"],
                "generator": r.get("generator", ""),
                "label": int(r["label"]),
                "input_mode": input_mode,
                "s_temp": s_temp,
                "score": s_temp,
                "seconds": round(time.monotonic() - t0, 4),
            }
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            if idx % 50 == 0 or idx == len(todo):
                print(json.dumps({"event": "score_cntf_progress", "done": idx, "total": len(todo)}), flush=True)


def score_skyra_branch(rows: list[dict], split: str, input_mode: str, out_path: Path, paths: dict, batch_size: int = 16):
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    for extra in ("/data/dualdet/new/skyra_v5_20261201", "/data/dualdet/new/skyra_g0_temporal_20261118_v001"):
        if extra not in sys.path and Path(extra).is_dir():
            sys.path.insert(0, extra)
    import official_model_engine as official

    canon_mode = MODE_TO_CANON[input_mode]
    source_code = dedent(inspect.getsource(official.ModelEngine.run_inference))
    prefix, sep, _ = source_code.partition("    outputs = self.llm.generate(")
    assert sep
    ns = dict(vars(official))
    exec(prefix + "    return llm_inputs\n", ns)
    build = ns["run_inference"]

    model_path = paths["checkpoints"]["skyra_rl"]
    engine = official.ModelEngine.__new__(official.ModelEngine)
    engine.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tok = engine.processor.tokenizer
    fake_id = tok.encode("Fake", add_special_tokens=False)[0]
    real_id = tok.encode("Real", add_special_tokens=False)[0]

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        limit_mm_per_prompt={"image": 16, "video": 0},
        max_model_len=8192,
        max_num_seqs=12,
        gpu_memory_utilization=0.82,
        enforce_eager=True,
        skip_mm_profiling=True,
        logprobs_mode="processed_logprobs",
        seed=42,
    )
    gen_params = SamplingParams(temperature=0, max_tokens=1024, seed=42)
    rescore_params = SamplingParams(temperature=0, max_tokens=1, logprobs=2, allowed_token_ids=[fake_id, real_id])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.is_file():
        for rec in load_json_or_jsonl(out_path):
            done.add(row_key(rec))
    todo = [r for r in rows if row_key(r) not in done]
    print(json.dumps({"event": "score_skyra_start", "split": split, "input": input_mode, "todo": len(todo), "total": len(rows)}), flush=True)

    def make_req(row: dict, rgbs: list, times_override):
        if split in ("dev", "vif"):
            folder = Path(row["directory"])
            img_paths = [str(folder / name) for name in row["frames"]]
            ts_p = folder / "timestamps.txt"
            times = list(map(float, ts_p.read_text().split())) if ts_p.is_file() else [i / 3.0 for i in range(len(img_paths))]
        else:
            img_paths = [f"frame_{i:02d}.png" for i in range(len(rgbs))]
            times = times_override or [round(i / 3.0, 2) for i in range(len(rgbs))]
        req = build(engine, img_paths, engine.build_user_prompt(img_paths, times))
        req["multi_modal_data"]["image"] = [Image.fromarray(im) for im in rgbs]
        return req

    with out_path.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), batch_size):
            chunk = todo[start : start + batch_size]
            loaded = [_load_rgb_frames_for_split(r, split, canon_mode) for r in chunk]
            reqs = [make_req(r, rgbs, times) for r, (rgbs, times) in zip(chunk, loaded)]
            outs = llm.generate(reqs, sampling_params=gen_params, use_tqdm=False)

            rescore_reqs = []
            meta = []
            for r, (rgbs, times), o in zip(chunk, loaded, outs):
                txt = o.outputs[0].text
                m = re.search(r"<answer>\s*(fake|real)", txt, re.I)
                missing_tag = m is None
                ans = m.group(1).capitalize() if m else "Real"
                reason = txt[: m.start(1)] if m else (txt + "\n<answer>")
                req = make_req(r, rgbs, times)
                p_ids = tok.encode(req.pop("prompt"), add_special_tokens=False)
                r_ids = tok.encode(reason, add_special_tokens=False)
                req["prompt_token_ids"] = p_ids + r_ids
                rescore_reqs.append(req)
                meta.append((r, ans, missing_tag, txt))

            routs = llm.generate(rescore_reqs, sampling_params=rescore_params, use_tqdm=False)
            for (r, ans, missing_tag, txt), ro in zip(meta, routs):
                probs = ro.outputs[0].logprobs[0]
                s_sem = float(probs[fake_id].logprob - probs[real_id].logprob)
                rec = {
                    "video_sha256": row_key(r),
                    "video_id": r["video_id"],
                    "generator": r.get("generator", ""),
                    "label": int(r["label"]),
                    "input_mode": input_mode,
                    "answer": ans,
                    "missing_answer_tag": missing_tag,
                    "s_sem": s_sem,
                    "score": s_sem,
                }
                f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
            print(json.dumps({"event": "score_skyra_progress", "done": min(len(todo), start + batch_size), "total": len(todo)}), flush=True)


# ---------------------------------------------------------------------------
# 3. Offline 2x2 Calibration, Bootstrap CI & Table 4 Emitter (Section 3 & 4)
# ---------------------------------------------------------------------------
def _load_dev_scores(path: Path, dev_manifest: Path = None) -> tuple[np.ndarray, np.ndarray]:
    if path.is_dir():
        import torch
        ys, ss = [], []
        for shard in sorted(path.glob("dev_shard_*.pt")):
            d = torch.load(shard, map_location="cpu", weights_only=False)
            ys.extend(int(x) for x in d["label"].tolist())
            ss.extend(float(x) for x in d["s_base"].tolist())
        return np.array(ys, dtype=np.int64), np.array(ss, dtype=np.float64)

    rows = load_json_or_jsonl(path)
    if dev_manifest is not None and dev_manifest.is_file() and "label" not in rows[0]:
        dev_rows = load_json_or_jsonl(dev_manifest)
        assert len(dev_rows) == len(rows)
        ys = np.array([int(r["label"]) for r in dev_rows], dtype=np.int64)
    else:
        ys = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    ss = np.array([extract_score(r) for r in rows], dtype=np.float64)
    return ys, ss


def fit_branch_calibration(ys: np.ndarray, ss: np.ndarray, center: bool) -> dict:
    ok = np.isfinite(ss)
    y_ok, s_ok = ys[ok], ss[ok]
    m0 = float(np.median(s_ok[y_ok == 0]))
    m1 = float(np.median(s_ok[y_ok == 1]))
    mu = 0.5 * (m0 + m1) if center else 0.0
    span_raw = 0.5 * (m1 - m0)
    degenerate = span_raw <= 1e-4
    return {
        "n_valid": int(ok.sum()),
        "n_invalid": int((~ok).sum()),
        "m_real": round(m0, 6),
        "m_fake": round(m1, 6),
        "mu": round(mu, 6),
        "span": round(span_raw, 6),
        "degenerate_or_inverted": degenerate,
    }


def _build_em_dict(meta_rows: list[dict], scores: np.ndarray) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for r, sc in zip(meta_rows, scores):
            tf.write(json.dumps({
                "video_id": r["video_id"],
                "generator": r.get("generator", ""),
                "label": int(r["label"]),
                "video_sha256": row_key(r),
                "score": float(sc),
            }) + "\n")
        tpath = tf.name
    d = em.load(tpath, thr=0.0)
    os.unlink(tpath)
    return d


def run_eval_2x2(args, paths: dict):
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    v3 = Path(paths["experiment_dirs"]["v3_e0_dir"])
    v5 = Path(paths["experiment_dirs"]["v5_dir"])
    v7 = Path(paths["experiment_dirs"]["v7_dir"])
    dev_manifest = Path(paths["datasets"]["vif_dev_manifest"])

    # Default paths reuse existing cached Raw Skyra + H.264 CN-TF scores
    dev_sem_raw_p = args.dev_sem_raw or (v7 / "dev_skyra_rl_rescored.jsonl")
    dev_sem_h264_p = args.dev_sem_h264 or (out_dir / "dev_skyra_h264.jsonl")
    dev_temp_raw_p = args.dev_temp_raw or (out_dir / "dev_cntf_raw.jsonl")
    dev_temp_h264_p = args.dev_temp_h264 or (v5 / "cache_lambda2")

    if args.split == "vif":
        test_sem_raw_p = args.test_sem_raw or (v3 / "E0/predictions_rescored.jsonl")
        test_sem_h264_p = args.test_sem_h264 or (out_dir / "vif_skyra_h264.jsonl")
        test_temp_raw_p = args.test_temp_raw or (out_dir / "vif_cntf_raw.jsonl")
        test_temp_h264_p = args.test_temp_h264 or (v5 / "final_eval_lambda2_VoVa_Full_fp075/predictions_lambda2_Base.jsonl")
    else:
        gdir = v7 / "genvideo"
        test_sem_raw_p = args.test_sem_raw or (gdir / "skyra_rl_val_rescored.jsonl")
        test_sem_h264_p = args.test_sem_h264 or (out_dir / "genvideo_skyra_h264.jsonl")
        test_temp_raw_p = args.test_temp_raw or (out_dir / "genvideo_cntf_raw.jsonl")
        test_temp_h264_p = args.test_temp_h264 or (gdir / "v5_l2_genvideo_val.jsonl")

    required = [dev_sem_raw_p, dev_sem_h264_p, dev_temp_raw_p, dev_temp_h264_p,
                test_sem_raw_p, test_sem_h264_p, test_temp_raw_p, test_temp_h264_p]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required score file(s) for 2x2 evaluation:\n  " + "\n  ".join(missing))

    cal = {
        "sem_raw": fit_branch_calibration(*_load_dev_scores(dev_sem_raw_p, dev_manifest), center=True),
        "sem_h264": fit_branch_calibration(*_load_dev_scores(dev_sem_h264_p, dev_manifest), center=True),
        "temp_raw": fit_branch_calibration(*_load_dev_scores(dev_temp_raw_p, dev_manifest), center=False),
        "temp_h264": fit_branch_calibration(*_load_dev_scores(dev_temp_h264_p, dev_manifest), center=False),
    }

    test_maps = {
        "sem_raw": {row_key(r): r for r in load_json_or_jsonl(test_sem_raw_p)},
        "sem_h264": {row_key(r): r for r in load_json_or_jsonl(test_sem_h264_p)},
        "temp_raw": {row_key(r): r for r in load_json_or_jsonl(test_temp_raw_p)},
        "temp_h264": {row_key(r): r for r in load_json_or_jsonl(test_temp_h264_p)},
    }
    common_keys = [
        k for k in test_maps["temp_h264"]
        if all(k in test_maps[m] for m in test_maps)
        and all(math.isfinite(extract_score(test_maps[m][k])) for m in test_maps)
    ]
    meta_rows = [test_maps["temp_h264"][k] for k in common_keys]

    def norm_vec(name: str) -> np.ndarray:
        raw_v = np.array([extract_score(test_maps[name][k]) for k in common_keys], dtype=np.float64)
        c = cal[name]
        span = max(1e-6, abs(c["span"]))
        return (raw_v - c["mu"]) / span

    z_sem_raw = norm_vec("sem_raw")
    z_sem_h264 = norm_vec("sem_h264")
    z_temp_raw = norm_vec("temp_raw")
    z_temp_h264 = norm_vec("temp_h264")

    def hybrid_or(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
        return 0.5 * np.maximum(z1, z2) + 0.25 * (z1 + z2)

    configs = {
        "A_Raw_Raw": ("DualDet (Raw / Raw)", hybrid_or(z_sem_raw, z_temp_raw)),
        "B_H264_H264": ("DualDet (H.264 / H.264)", hybrid_or(z_sem_h264, z_temp_h264)),
        "C_H264_Raw": ("DualDet (H.264 / Raw)", hybrid_or(z_sem_h264, z_temp_raw)),
        "D_Raw_H264": ("DualDet (Raw / H.264)", hybrid_or(z_sem_raw, z_temp_h264)),
    }

    summary = {
        "split": args.split,
        "n_common_valid": len(common_keys),
        "n_per_file": {k: len(v) for k, v in test_maps.items()},
        "dev_calibration": cal,
        "configs": {},
        "paired_diffs": {},
    }

    if args.split == "vif":
        em_dicts = {}
        for cid, (label, sc) in configs.items():
            d = _build_em_dict(meta_rows, sc)
            em_dicts[cid] = d
            pm = em.evaluate(d)["paired_macro"]
            summary["configs"][cid] = {
                "label": label,
                "acc": round(pm["acc"] * 100.0, 2),
                "recall": round(pm["recall"] * 100.0, 2),
                "spec": round(pm["specificity"] * 100.0, 2),
                "f1": round(pm["f1"] * 100.0, 2),
                "auroc": round(pm["auroc"] * 100.0, 2),
            }
        for cmp_id in ("A_Raw_Raw", "B_H264_H264", "C_H264_Raw"):
            ci = em.bootstrap(em_dicts["D_Raw_H264"], em_dicts[cmp_id], n=args.boot, seed=42, keys=["acc", "recall", "specificity", "f1", "auroc"])
            summary["paired_diffs"][f"D_minus_{cmp_id}"] = {
                k: {"diff": round(v["diff"] * 100.0, 2), "lo": round(v["lo"] * 100.0, 2), "hi": round(v["hi"] * 100.0, 2)}
                for k, v in ci.items()
            }
    else:
        labels = np.array([int(r["label"]) for r in meta_rows], dtype=np.int64)
        gens = [r["generator"] for r in meta_rows]
        real_idx = np.where(labels == 0)[0]
        gen_to_idx = {
            g: np.array([i for i in range(len(meta_rows)) if labels[i] == 1 and gens[i] == g], dtype=np.int64)
            for g in sorted({gens[i] for i in range(len(meta_rows)) if labels[i] == 1})
        }
        preds_map = {}
        for cid, (label, sc) in configs.items():
            p = (sc > 0.0).astype(np.int64)
            preds_map[cid] = p
            m = _genvideo_macro_metrics(p, real_idx, gen_to_idx)
            summary["configs"][cid] = {
                "label": label,
                "bal_acc": round(m["macro_bal_acc"], 2),
                "recall": round(m["macro_recall"], 2),
                "spec": round(m["real_spec"], 2),
                "bal_f1": round(m["macro_bal_f1"], 2),
            }
        rng = np.random.default_rng(42)
        gen_names = list(gen_to_idx.keys())
        boot_store = {c: [] for c in ("A_Raw_Raw", "B_H264_H264", "C_H264_Raw")}
        for _ in range(args.boot):
            r_draw = real_idx[rng.integers(0, len(real_idx), size=len(real_idx))]
            f_draws = {g: gen_to_idx[g][rng.integers(0, len(gen_to_idx[g]), size=len(gen_to_idx[g]))] for g in gen_names}

            def _ba(p):
                sp = float(np.mean(p[r_draw] == 0)) * 100.0
                return float(np.mean([0.5 * (float(np.mean(p[f_draws[g]] == 1)) * 100.0 + sp) for g in gen_names]))

            d_ba = _ba(preds_map["D_Raw_H264"])
            for c in boot_store:
                boot_store[c].append(d_ba - _ba(preds_map[c]))
        for c, vals in boot_store.items():
            summary["paired_diffs"][f"D_minus_{c}_bal_acc"] = {
                "diff": round(summary["configs"]["D_Raw_H264"]["bal_acc"] - summary["configs"][c]["bal_acc"], 2),
                "lo": round(float(np.percentile(vals, 2.5)), 2),
                "hi": round(float(np.percentile(vals, 97.5)), 2),
            }

    out_json = out_dir / f"summary_2x2_{args.split}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.split == "vif":
        print("\n% Ready-to-paste LaTeX rows for Table 4 (Semantic / Temporal):")
        for cid in ("A_Raw_Raw", "B_H264_H264", "C_H264_Raw", "D_Raw_H264"):
            r = summary["configs"][cid]
            print(f"{r['label']} & {r['acc']:.2f} & {r['recall']:.2f} & {r['spec']:.2f} & {r['f1']:.2f} & {r['auroc']:.2f} \\\\")


def main():
    paths = load_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["audit", "score_missing", "eval_2x2"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/data/dualdet/new/icme2027_2x2"))
    ap.add_argument("--split", choices=["dev", "vif", "genvideo"], default="vif")
    ap.add_argument("--branch", choices=["cntf", "skyra"], default="cntf")
    ap.add_argument("--input", dest="input_mode", choices=["raw", "h264"], default="raw")
    ap.add_argument("--backbone", default="lambda2")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--skyra-train-manifest", type=Path, default=None)
    ap.add_argument("--genvideo-manifest", type=Path, default=None)
    # Optional custom score file overrides for eval_2x2
    ap.add_argument("--dev-sem-raw", type=Path, default=None)
    ap.add_argument("--dev-sem-h264", type=Path, default=None)
    ap.add_argument("--dev-temp-raw", type=Path, default=None)
    ap.add_argument("--dev-temp-h264", type=Path, default=None)
    ap.add_argument("--test-sem-raw", type=Path, default=None)
    ap.add_argument("--test-sem-h264", type=Path, default=None)
    ap.add_argument("--test-temp-raw", type=Path, default=None)
    ap.add_argument("--test-temp-h264", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "audit":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "dev_overlap": audit_dev_overlap(
                Path(paths["datasets"]["vif_train_manifest"]),
                Path(paths["datasets"]["vif_dev_manifest"]),
                Path(paths["datasets"]["vif_bench_manifest"]),
                args.skyra_train_manifest,
            ),
            "vifbench_units": audit_vifbench_units(Path(paths["datasets"]["vif_bench_manifest"])),
        }
        v7 = Path(paths["experiment_dirs"]["v7_dir"])
        g_v5 = v7 / "genvideo/v5_l2_genvideo_val.jsonl"
        g_sky = v7 / "genvideo/skyra_rl_val_rescored.jsonl"
        if g_v5.is_file() and g_sky.is_file():
            report["genvideo_audit"] = audit_genvideo_shared_real_bootstrap(
                g_v5, g_sky, CODE_ROOT / "configs/frozen_decision_v7_dev.json", n_boot=args.boot
            )
        else:
            report["genvideo_audit"] = f"skipped (missing {g_v5} or {g_sky})"
        out_p = args.out_dir / "protocol_audit.json"
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.mode == "score_missing":
        rows = _resolve_manifest(args.split, paths, args.genvideo_manifest)
        out_path = args.out_dir / f"{args.split}_{args.branch}_{args.input_mode}.jsonl"
        if args.branch == "cntf":
            score_cntf_branch(rows, args.split, args.input_mode, out_path, backbone=args.backbone)
        else:
            score_skyra_branch(rows, args.split, args.input_mode, out_path, paths, batch_size=args.batch_size)
        return

    if args.mode == "eval_2x2":
        run_eval_2x2(args, paths)


if __name__ == "__main__":
    main()
