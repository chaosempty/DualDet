"""Controlled Codec-Normalization Diagnostic Probe (Raw PNG vs. H.264 yuv420p) on Baseline MLLM Detectors.

Strictly holds each baseline MLLM's weights fixed and toggles ONLY the input codec regime:
  - raw  : canon_mode="none"       (unnormalized PNG frames)
  - h264 : canon_mode="dup5_crf23" (deterministic H.264 yuv420p, CRF=23)

Models evaluated (both are frozen baseline MLLM detectors, NOT the final DualDet model):
  1. skyra   : Official Skyra-RL (7B) CoT reasoning MLLM detector (skyra_py / vLLM env)
  2. lambda0 : Baseline Qwen2.5-VL-7B discriminative MLLM detector trained w/o H.264 norm (train_py env)

Usage on GPU server:
  # Step 1: Run baseline discriminative MLLM (lambda0) under Raw vs. H.264 (~2-3 min)
  /data/dualdet/ai/deepvrm_video_v001/env_v001/bin/python diag_codec_probe.py --branch lambda0

  # Step 2: Run traditional CoT MLLM (Skyra-RL) under Raw vs. H.264 (~4-6 min)
  /opt/conda/envs/skyra/bin/python diag_codec_probe.py --branch skyra

  # Step 3: Print publication summary table & save codec_probe_summary.json
  python diag_codec_probe.py --branch summarize
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
try:
    import _bootstrap  # noqa: E402,F401
except ImportError:
    pass

import argparse
from collections import defaultdict
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
from textwrap import dedent
import time

import numpy as np

V3_E0_SKYRA = Path("/data/dualdet/new/skyra_tsr_v3_20261126/E0/predictions_rescored.jsonl")
V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")
SOURCE = Path("/data/dualdet/new/skyra_g0_temporal_20261118_v001")
DEFAULT_OUT = Path("/data/dualdet/codec_diag")

# Frozen D-dev calibration constants for Skyra-RL z1 (for reference alongside raw <answer>)
MU_SEM = -16.703125
SIGMA_SEM = 8.703125

MODES = ("raw", "h264")
MODE_TO_CANON = {
    "raw": "none",
    "h264": "dup5_crf23",
}


def norm_id(v: str) -> str:
    return os.path.basename(str(v).rstrip("/")).replace(" ", "_").removesuffix(".mp4")


def real_source(video_id: str) -> str:
    b = norm_id(video_id)
    if re.search(r"-\d+$", b):
        return "Panda-70M"
    if re.search(r"_\d{6}_\d{6}$", b):
        return "Kinetics-400"
    return "HD-VILA"


def is_i2v_row(row: dict) -> bool:
    gen = row.get("generator", "")
    return ("I2V" in gen) or gen.endswith("-I")


def row_uid(r: dict) -> str:
    return r.get("video_sha256") or f"{r['label']}|{r.get('generator', '')}|{r['video_id']}"


def select_rows(
    all_rows: list[dict],
    full: bool,
    n_hdvila: int,
    n_other_real: int,
    fake_per_gen: int,
) -> list[dict]:
    """Deterministically select a balanced ViF-Bench slice covering HD-VILA real + all generators."""
    if full:
        return all_rows

    hdvila_reals = []
    other_reals = []
    fakes_by_gen = defaultdict(list)

    for r in all_rows:
        if int(r["label"]) == 0:
            if real_source(r["video_id"]) == "HD-VILA":
                hdvila_reals.append(r)
            else:
                other_reals.append(r)
        else:
            fakes_by_gen[r.get("generator", "unknown")].append(r)

    def pick_uniform(items: list[dict], k: int) -> list[dict]:
        items_sorted = sorted(items, key=row_uid)
        if k <= 0 or k >= len(items_sorted):
            return items_sorted
        idxs = np.linspace(0, len(items_sorted) - 1, k).round().astype(int).tolist()
        return [items_sorted[i] for i in idxs]

    chosen = []
    chosen.extend(pick_uniform(hdvila_reals, n_hdvila))
    if n_other_real > 0:
        chosen.extend(pick_uniform(other_reals, n_other_real))
    for gen in sorted(fakes_by_gen):
        chosen.extend(pick_uniform(fakes_by_gen[gen], fake_per_gen))
    return chosen


def run_discriminative_mllm(rows: list[dict], out_dir: Path, modes: list[str], backbone: str):
    """Run frozen discriminative MLLM baseline (default: lambda0) under Raw vs. H.264."""
    import torch

    sys.path.insert(0, str(V5_DIR))
    from canon_io_v5 import load_frames_v5
    from pipeline_v5 import DualTowerScorer

    torch.set_num_threads(4)
    scorer = DualTowerScorer(backbone)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        canon_mode = MODE_TO_CANON[mode]
        out_path = out_dir / f"mllm_{backbone}_{mode}.jsonl"
        done_ids = set()
        if out_path.is_file():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec.get("uid") or row_uid(rec))

        todo = [r for r in rows if row_uid(r) not in done_ids]
        print(
            json.dumps(
                {
                    "event": "discriminative_mllm_start",
                    "backbone": backbone,
                    "mode": mode,
                    "canon_mode": canon_mode,
                    "todo": len(todo),
                    "total": len(rows),
                }
            ),
            flush=True,
        )
        if not todo:
            continue

        with out_path.open("a", encoding="utf-8") as f:
            for idx, r in enumerate(todo, 1):
                t0 = time.monotonic()
                rgbs = load_frames_v5(r, canon_mode=canon_mode)
                s_base = float(scorer.score_only(rgbs, fps=3.0))
                rec = {
                    "uid": row_uid(r),
                    "video_id": r["video_id"],
                    "generator": r.get("generator", ""),
                    "real_source": real_source(r["video_id"]) if int(r["label"]) == 0 else "",
                    "is_i2v": is_i2v_row(r) if int(r["label"]) == 1 else False,
                    "label": int(r["label"]),
                    "mode": mode,
                    "score": s_base,
                    "pred": 1 if s_base > 0.0 else 0,
                    "seconds": round(time.monotonic() - t0, 4),
                }
                f.write(json.dumps(rec, allow_nan=False) + "\n")
                f.flush()
                if idx % 25 == 0 or idx == len(todo):
                    print(
                        json.dumps(
                            {
                                "event": "discriminative_mllm_progress",
                                "backbone": backbone,
                                "mode": mode,
                                "done": idx,
                                "total": len(todo),
                            }
                        ),
                        flush=True,
                    )


def run_skyra(rows: list[dict], out_dir: Path, modes: list[str], batch_size: int):
    """Run frozen official Skyra-RL CoT MLLM detector under Raw vs. H.264."""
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
        max_model_len=8192,
        max_num_seqs=12,
        gpu_memory_utilization=0.82,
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

    def make_req(row: dict, rgbs: list):
        folder = Path(row["directory"])
        paths = [str(folder / name) for name in row["frames"]]
        ts_p = folder / "timestamps.txt"
        times = list(map(float, ts_p.read_text().split())) if ts_p.is_file() else [i / 3.0 for i in range(len(paths))]
        req = build(engine, paths, engine.build_user_prompt(paths, times))
        req["multi_modal_data"]["image"] = [Image.fromarray(im) for im in rgbs]
        return req

    for mode in modes:
        canon_mode = MODE_TO_CANON[mode]
        out_path = out_dir / f"skyra_rl_{mode}.jsonl"
        if mode == "raw" and V3_E0_SKYRA.is_file():
            e0_map = {}
            for line in V3_E0_SKYRA.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    e0_map[rec["video_sha256"]] = rec
            if all(row_uid(r) in e0_map for r in rows):
                with out_path.open("w", encoding="utf-8") as f:
                    for r in rows:
                        e = e0_map[row_uid(r)]
                        ans = str(e.get("answer", "Real"))
                        s_sem = float(e["score"])
                        z1 = (s_sem - MU_SEM) / SIGMA_SEM
                        rec = {
                            "uid": row_uid(r),
                            "video_id": r["video_id"],
                            "generator": r.get("generator", ""),
                            "real_source": real_source(r["video_id"]) if int(r["label"]) == 0 else "",
                            "is_i2v": is_i2v_row(r) if int(r["label"]) == 1 else False,
                            "label": int(r["label"]),
                            "mode": "raw",
                            "answer": ans,
                            "pred_answer": 1 if ans.lower() == "fake" else 0,
                            "s_sem": s_sem,
                            "score": z1,
                            "pred": 1 if z1 > 0.0 else 0,
                            "response": e.get("response", ""),
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(json.dumps({"event": "skyra_raw_reused_from_e0", "n": len(rows)}), flush=True)
                continue
        done_ids = set()
        if out_path.is_file():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec.get("uid") or row_uid(rec))

        todo = [r for r in rows if row_uid(r) not in done_ids]
        print(
            json.dumps(
                {
                    "event": "skyra_codec_start",
                    "mode": mode,
                    "canon_mode": canon_mode,
                    "todo": len(todo),
                    "total": len(rows),
                }
            ),
            flush=True,
        )
        if not todo:
            continue

        with out_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(todo), batch_size):
                chunk = todo[start : start + batch_size]
                rgbs_chunk = [load_frames_v5(r, canon_mode=canon_mode) for r in chunk]
                reqs = [make_req(r, rgbs) for r, rgbs in zip(chunk, rgbs_chunk)]
                outs = llm.generate(reqs, sampling_params=gen_params, use_tqdm=False)

                rescore_reqs = []
                meta = []
                for r, rgbs, o in zip(chunk, rgbs_chunk, outs):
                    txt = o.outputs[0].text
                    m = re.search(r"<answer>\s*(fake|real)", txt, re.I)
                    ans = m.group(1).capitalize() if m else "Real"
                    reason = txt[: m.start(1)] if m else (txt + "\n<answer>")
                    req = make_req(r, rgbs)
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
                        "real_source": real_source(r["video_id"]) if int(r["label"]) == 0 else "",
                        "is_i2v": is_i2v_row(r) if int(r["label"]) == 1 else False,
                        "label": int(r["label"]),
                        "mode": mode,
                        "answer": ans,
                        "pred_answer": 1 if ans.lower() == "fake" else 0,
                        "s_sem": s_sem,
                        "score": z1,
                        "pred": 1 if z1 > 0.0 else 0,
                        "response": txt,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                print(
                    json.dumps(
                        {
                            "event": "skyra_codec_progress",
                            "mode": mode,
                            "done": min(len(todo), start + batch_size),
                            "total": len(todo),
                        }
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


def summarize(out_dir: Path):
    print(f"\n=== Controlled Codec Diagnostic Summary ({out_dir}) ===\n")
    header = (
        f"{'Model':<20} {'Mode':<6} {'N_hd':>5} {'N_real':>6} {'N_fake':>6} "
        f"{'HD_Spec(%)':>11} {'All_Spec(%)':>12} {'Fake_R(%)':>10} {'BalAcc(%)':>10} {'AUROC(%)':>9}"
    )
    print(header)
    print("-" * len(header))

    candidates = [
        ("Skyra-RL (answer)", "skyra_rl_{mode}.jsonl", "pred_answer", "score"),
        ("Skyra-RL (z1>0)", "skyra_rl_{mode}.jsonl", "pred", "score"),
        ("MLLM-Base (lambda0)", "mllm_lambda0_{mode}.jsonl", "pred", "score"),
        ("CN-TF (lambda2)", "mllm_lambda2_{mode}.jsonl", "pred", "score"),
    ]

    summary = {}
    for label, pat, pred_key, score_key in candidates:
        for mode in MODES:
            p = out_dir / pat.format(mode=mode)
            if not p.is_file():
                continue
            recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            reals = [r for r in recs if int(r["label"]) == 0]
            hd_reals = [r for r in reals if (r.get("real_source") or real_source(r["video_id"])) == "HD-VILA"]
            fakes = [r for r in recs if int(r["label"]) == 1]

            hd_spec = 100.0 * sum(int(r[pred_key]) == 0 for r in hd_reals) / max(1, len(hd_reals))
            all_spec = 100.0 * sum(int(r[pred_key]) == 0 for r in reals) / max(1, len(reals))
            fake_r = 100.0 * sum(int(r[pred_key]) == 1 for r in fakes) / max(1, len(fakes))
            bal_acc = 0.5 * (all_spec + fake_r)
            auroc = compute_auroc([int(r["label"]) for r in recs], [float(r[score_key]) for r in recs])

            print(
                f"{label:<20} {mode:<6} {len(hd_reals):>5} {len(reals):>6} {len(fakes):>6} "
                f"{hd_spec:>11.2f} {all_spec:>12.2f} {fake_r:>10.2f} {bal_acc:>10.2f} {auroc:>9.2f}"
            )
            summary.setdefault(label, {})[mode] = {
                "n_hdvila_real": len(hd_reals),
                "n_all_real": len(reals),
                "n_fake": len(fakes),
                "hdvila_spec": round(hd_spec, 2),
                "hdvila_fpr": round(100.0 - hd_spec, 2),
                "all_real_spec": round(all_spec, 2),
                "fake_recall": round(fake_r, 2),
                "bal_acc": round(bal_acc, 2),
                "auroc": round(auroc, 2),
            }

    if summary:
        out_json = out_dir / "codec_probe_summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved JSON summary to: {out_json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", choices=["skyra", "lambda0", "lambda2", "summarize"], required=True)
    ap.add_argument("--manifest", type=Path, default=V4_DIR / "bench_v4.json")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--full", action="store_true", help="Evaluate all 3,160 ViF-Bench videos.")
    ap.add_argument("--n-hdvila", type=int, default=100, help="Number of HD-VILA real clips (when not --full).")
    ap.add_argument("--n-other-real", type=int, default=50, help="Number of non-HD-VILA real clips (when not --full).")
    ap.add_argument("--fake-per-gen", type=int, default=10, help="Synthetic clips per generator (when not --full).")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    if args.branch == "summarize":
        summarize(args.out_dir)
        return

    all_rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = select_rows(
        all_rows,
        full=args.full,
        n_hdvila=args.n_hdvila,
        n_other_real=args.n_other_real,
        fake_per_gen=args.fake_per_gen,
    )
    print(
        json.dumps(
            {
                "event": "selected_codec_probe_rows",
                "branch": args.branch,
                "n_total": len(rows),
                "n_hdvila_real": sum(int(r["label"]) == 0 and real_source(r["video_id"]) == "HD-VILA" for r in rows),
                "n_other_real": sum(int(r["label"]) == 0 and real_source(r["video_id"]) != "HD-VILA" for r in rows),
                "n_fake": sum(int(r["label"]) == 1 for r in rows),
                "modes": args.modes,
            }
        ),
        flush=True,
    )

    if args.branch == "skyra":
        run_skyra(rows, args.out_dir, args.modes, args.batch_size)
    elif args.branch in ("lambda0", "lambda2"):
        run_discriminative_mllm(rows, args.out_dir, args.modes, backbone=args.branch)


if __name__ == "__main__":
    main()
