"""Temporal Artifact Diagnostic Probe for DualDet (CN-TDM vs. Skyra-RL).

Tests whether CN-TDM genuinely relies on inter-frame temporal dynamics (rather than static spatial shortcuts)
on ViF-Bench I2V subsets under three controlled temporal conditions with identical per-frame pixel content:
  1. normal       : Original frame order [0, 1, ..., 15]
  2. shuffle      : Deterministic random permutation of the 16 frames (destroys motion continuity)
  3. static_first : Repeat frame 0 sixteen times [0, 0, ..., 0] (zero motion; authentic I2V first frame)

Usage on GPU server:
  # Step 1: Run CN-TDM branch (uses train_py environment)
  /data/dualdet/ai/deepvrm_video_v001/env_v001/bin/python diag_temporal_probe.py --branch cntdm

  # Step 2: Run Skyra-RL branch (uses skyra_py / vLLM environment)
  /opt/conda/envs/skyra/bin/python diag_temporal_probe.py --branch skyra

  # Step 3: Summarize & compare both branches (any Python)
  python diag_temporal_probe.py --branch summarize
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
try:
    import _bootstrap  # noqa: E402,F401
except ImportError:
    pass

import argparse
import hashlib
import inspect
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from textwrap import dedent

import numpy as np

V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")
SOURCE = Path("/data/dualdet/new/skyra_g0_temporal_20261118_v001")
DEFAULT_OUT = Path("/data/dualdet/new/skyra_v7_20261202/temporal_diag")

# Frozen D-dev calibration constants from Plan B (zero test-set leakage)
MU_SEM = -16.703125
SIGMA_SEM = 8.703125
SIGMA_TEMP = 9.875001

I2V_GENERATORS = {
    "Wan2.2-TI2V-5B-I",
    "HunyuanVideo-I2V",
    "Wan2.2-I2V-14B",
    "SkyReels-V2-I2V",
    "LTX-Video-13B-I",
}

MODES = ("normal", "shuffle", "static_first")


def is_i2v_row(row: dict) -> bool:
    gen = row.get("generator", "")
    return (gen in I2V_GENERATORS) or ("I2V" in gen) or gen.endswith("-I")


def select_rows(all_rows: list[dict], i2v_only: bool, max_per_gen: int) -> list[dict]:
    """Select I2V fake clips + paired real clips (or all bench_v4 rows if --all-subsets)."""
    if not i2v_only:
        rows = all_rows
    else:
        i2v_fakes = [r for r in all_rows if int(r["label"]) == 1 and is_i2v_row(r)]
        # Include paired real videos if pair_id exists; otherwise include all HD-VILA reals
        fake_pairs = {r.get("pair_id") for r in i2v_fakes if r.get("pair_id") is not None}
        if fake_pairs:
            reals = [r for r in all_rows if int(r["label"]) == 0 and r.get("pair_id") in fake_pairs]
        else:
            reals = [r for r in all_rows if int(r["label"]) == 0]
        rows = i2v_fakes + reals

    if max_per_gen > 0:
        buckets = defaultdict(list)
        for r in rows:
            key = (int(r["label"]), r.get("generator", "real"))
            if len(buckets[key]) < max_per_gen:
                buckets[key].append(r)
        rows = [r for k in sorted(buckets) for r in buckets[k]]
    return rows


def apply_temporal_mode(frames: list, mode: str, video_key: str) -> list:
    """Apply controlled temporal perturbation without altering any individual frame's pixels."""
    n = len(frames)
    if mode == "normal":
        return frames
    if mode == "static_first":
        return [frames[0]] * n
    if mode == "shuffle":
        seed = int(hashlib.md5(video_key.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n).tolist()
        # Ensure permutation is not accidentally identity
        if perm == list(range(n)) and n > 1:
            perm[0], perm[-1] = perm[-1], perm[0]
        return [frames[i] for i in perm]
    raise ValueError(f"Unknown mode: {mode}")


def row_uid(r: dict) -> str:
    return r.get("video_sha256") or f"{r['label']}|{r.get('generator', '')}|{r['video_id']}"


def run_cntdm(rows: list[dict], out_dir: Path, modes: list[str], backbone: str):
    import torch

    sys.path.insert(0, str(V5_DIR))
    from canon_io_v5 import load_frames_v5
    from pipeline_v5 import DualTowerScorer, get_canon_mode

    torch.set_num_threads(4)
    canon_mode = get_canon_mode()
    scorer = DualTowerScorer(backbone)
    out_dir.mkdir(parents=True, exist_ok=True)

    done_by_mode = {}
    out_paths = {}
    for mode in modes:
        p = out_dir / f"cntdm_{backbone}_{mode}.jsonl"
        out_paths[mode] = p
        done_ids = set()
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec.get("uid") or row_uid(rec))
        done_by_mode[mode] = done_ids

    todo = [r for r in rows if any(row_uid(r) not in done_by_mode[m] for m in modes)]
    print(json.dumps({"event": "cntdm_start_singlepass", "modes": modes, "todo": len(todo), "total": len(rows)}), flush=True)
    if not todo:
        return

    files = {m: out_paths[m].open("a", encoding="utf-8") for m in modes}
    try:
        for idx, r in enumerate(todo, 1):
            t0 = time.monotonic()
            uid = row_uid(r)
            # Canonicalize ONCE per video so per-frame pixels are 100% identical across all modes (3x fewer ffmpeg calls)
            rgbs = load_frames_v5(r, canon_mode=canon_mode)
            for mode in modes:
                if uid in done_by_mode[mode]:
                    continue
                rgbs_mod = apply_temporal_mode(rgbs, mode, uid)
                s_base, _, _ = scorer.score_and_extract(rgbs_mod, fps=3.0, need_vo=False, need_va=False)
                z2 = float(s_base) / SIGMA_TEMP
                rec = {
                    "uid": uid,
                    "video_id": r["video_id"],
                    "generator": r.get("generator", ""),
                    "label": int(r["label"]),
                    "mode": mode,
                    "s_temp": float(s_base),
                    "z2": z2,
                    "pred": 1 if z2 > 0.0 else 0,
                    "seconds": round(time.monotonic() - t0, 4),
                }
                files[mode].write(json.dumps(rec, allow_nan=False) + "\n")
                files[mode].flush()
                done_by_mode[mode].add(uid)
            if idx % 25 == 0 or idx == len(todo):
                print(
                    json.dumps({"event": "cntdm_progress", "done": idx, "total": len(todo)}),
                    flush=True,
                )
    finally:
        for f in files.values():
            f.close()


def run_skyra(rows: list[dict], out_dir: Path, modes: list[str], batch_size: int):
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(V5_DIR))
    import official_model_engine as official
    from canon_io_v5 import load_frames_v5

    source = dedent(inspect.getsource(official.ModelEngine.run_inference))
    prefix, separator, _ = source.partition("    outputs = self.llm.generate(")
    assert separator
    namespace = dict(vars(official))
    exec(prefix + "    return llm_inputs\n", namespace)
    build = namespace["run_inference"]

    engine = official.ModelEngine.__new__(official.ModelEngine)
    model_path = str(SOURCE / "weights/Skyra-RL")
    engine.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tok = engine.processor.tokenizer
    fake_id = tok.encode("Fake", add_special_tokens=False)[0]
    real_id = tok.encode("Real", add_special_tokens=False)[0]

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        limit_mm_per_prompt={"image": 16, "video": 0},
        max_model_len=12288,
        max_num_seqs=4,
        gpu_memory_utilization=0.78,
        enforce_eager=True,
        skip_mm_profiling=True,
        logprobs_mode="processed_logprobs",
        seed=42,
    )

    gen_params = SamplingParams(temperature=0, max_tokens=1024, seed=42)
    rescore_params = SamplingParams(
        temperature=0, max_tokens=1, logprobs=2, allowed_token_ids=[fake_id, real_id]
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_req(row: dict, mode: str):
        folder = Path(row["directory"])
        paths = [str(folder / name) for name in row["frames"]]
        ts_p = folder / "timestamps.txt"
        times = list(map(float, ts_p.read_text().split())) if ts_p.is_file() else [i / 3.0 for i in range(len(paths))]
        req = build(engine, paths, engine.build_user_prompt(paths, times))
        rgbs = load_frames_v5(row, canon_mode="none")
        rgbs_mod = apply_temporal_mode(rgbs, mode, row.get("video_sha256", row["video_id"]))
        req["multi_modal_data"]["image"] = [Image.fromarray(im) for im in rgbs_mod]
        return req

    for mode in modes:
        out_path = out_dir / f"skyra_rl_{mode}.jsonl"
        done_ids = set()
        if out_path.is_file():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec.get("uid") or row_uid(rec))
        todo = [r for r in rows if row_uid(r) not in done_ids]
        print(json.dumps({"event": "skyra_start", "mode": mode, "todo": len(todo), "total": len(rows)}), flush=True)
        if not todo:
            continue

        with out_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(todo), batch_size):
                chunk = todo[start : start + batch_size]
                reqs = [make_req(r, mode) for r in chunk]
                outs = llm.generate(reqs, sampling_params=gen_params, use_tqdm=False)

                rescore_reqs = []
                meta = []
                for r, o in zip(chunk, outs):
                    txt = o.outputs[0].text
                    m = re.search(r"<answer>\s*(fake|real)", txt, re.I)
                    ans = m.group(1).capitalize() if m else "Real"
                    reason = txt[: m.start(1)] if m else (txt + "\n<answer>")
                    req = make_req(r, mode)
                    p_ids = tok.encode(req.pop("prompt"), add_special_tokens=False)
                    r_ids = tok.encode(reason, add_special_tokens=False)
                    req["prompt_token_ids"] = p_ids + r_ids
                    rescore_reqs.append(req)
                    meta.append((r, ans, txt))

                routs = llm.generate(rescore_reqs, sampling_params=rescore_params, use_tqdm=False)
                for (r, ans, txt), ro in zip(meta, routs):
                    probs = ro.outputs[0].logprobs[0]
                    s_sem = float(probs[fake_id].logprob - probs[real_id].logprob)
                    assert math.isfinite(s_sem)
                    z1 = (s_sem - MU_SEM) / SIGMA_SEM
                    rec = {
                        "uid": row_uid(r),
                        "video_id": r["video_id"],
                        "generator": r.get("generator", ""),
                        "label": int(r["label"]),
                        "mode": mode,
                        "answer": ans,
                        "s_sem": s_sem,
                        "z1": z1,
                        "pred": 1 if z1 > 0.0 else 0,
                        "response": txt,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                print(
                    json.dumps(
                        {"event": "skyra_progress", "mode": mode, "done": min(len(todo), start + batch_size), "total": len(todo)}
                    ),
                    flush=True,
                )


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return 100.0 * wins / (len(pos) * len(neg))


def summarize(out_dir: Path, backbone: str):
    print(f"\n=== Temporal Diagnostic Summary ({out_dir}) ===\n")
    header = f"{'Branch':<14} {'Mode':<14} {'N_fake':>6} {'N_real':>6} {'I2V_R(%)':>9} {'Real_Spec(%)':>13} {'AUROC(%)':>9} {'Mean_Fake_z':>12} {'Mean_Real_z':>12}"
    print(header)
    print("-" * len(header))

    for branch_name, pattern, score_key in [
        ("CN-TDM", f"cntdm_{backbone}_{{mode}}.jsonl", "z2"),
        ("Skyra-RL", "skyra_rl_{mode}.jsonl", "z1"),
    ]:
        for mode in MODES:
            p = out_dir / pattern.format(mode=mode)
            if not p.is_file():
                continue
            recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            fakes = [r for r in recs if int(r["label"]) == 1]
            reals = [r for r in recs if int(r["label"]) == 0]
            recall = 100.0 * sum(r["pred"] == 1 for r in fakes) / max(1, len(fakes))
            spec = 100.0 * sum(r["pred"] == 0 for r in reals) / max(1, len(reals))
            auroc = compute_auroc([int(r["label"]) for r in recs], [float(r[score_key]) for r in recs])
            mf = float(np.mean([float(r[score_key]) for r in fakes])) if fakes else float("nan")
            mr = float(np.mean([float(r[score_key]) for r in reals])) if reals else float("nan")
            print(
                f"{branch_name:<14} {mode:<14} {len(fakes):>6} {len(reals):>6} {recall:>9.2f} {spec:>13.2f} {auroc:>9.2f} {mf:>12.3f} {mr:>12.3f}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", choices=["cntdm", "skyra", "summarize"], required=True)
    ap.add_argument("--manifest", type=Path, default=V4_DIR / "bench_v4.json")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--backbone", default="lambda2")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--all-subsets", action="store_true", help="Evaluate all ViF-Bench subsets instead of I2V only.")
    ap.add_argument(
        "--max-per-gen",
        type=int,
        default=0,
        help="Optional cap per (label, generator) for a quick smoke check (0 = full I2V subsets).",
    )
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    if args.branch == "summarize":
        summarize(args.out_dir, args.backbone)
        return

    all_rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = select_rows(all_rows, i2v_only=not args.all_subsets, max_per_gen=args.max_per_gen)
    print(
        json.dumps(
            {
                "event": "selected_rows",
                "branch": args.branch,
                "n_total": len(rows),
                "n_fake": sum(int(r["label"]) == 1 for r in rows),
                "n_real": sum(int(r["label"]) == 0 for r in rows),
                "modes": args.modes,
            }
        ),
        flush=True,
    )

    if args.branch == "cntdm":
        run_cntdm(rows, args.out_dir, args.modes, args.backbone)
    elif args.branch == "skyra":
        run_skyra(rows, args.out_dir, args.modes, args.batch_size)


if __name__ == "__main__":
    main()
