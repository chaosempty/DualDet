"""Sharded Multi-GPU ViF-Bench Inference for #1 D-dev Champion (lambda2 + VoVa_Full_fp075).

Splits bench_v4.json (3,160 videos) across all currently idle GPUs (up to 3 GPUs -> ~38 minutes total!),
merges shards in exact manifest order, computes full Paired-Macro & Overall metrics + 2000-iter bootstrap vs Skyra.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
V4_DIR = ROOT.parent / "skyra_d3_v4_20261130"
PYTHON = "/data/dualdet/ai/deepvrm_video_v001/env_v001/bin/python"
sys.path.insert(0, str(ROOT))

from canon_io_v5 import load_batch_parallel
from pipeline_v5 import DualTowerScorer, E0_PRED_PATH, L0_HIST_PATH, emit, get_canon_mode, write_json
from vova_d3_adapter import VoVaDebiasedD3Adapter
import eval_metrics as em


def run_worker_shard(backbone: str, variant: str, start_idx: int, end_idx: int, out_shard: Path):
    torch.set_num_threads(4)
    canon_mode = get_canon_mode()
    rows = json.loads((V4_DIR / "bench_v4.json").read_text())[start_idx:end_idx]
    done = [json.loads(l) for l in out_shard.read_text().splitlines()] if out_shard.is_file() else []
    if len(done) == len(rows):
        return

    scorer = DualTowerScorer(backbone)
    ckpt_dir = ROOT / f"track_a_{backbone}"
    ckpt = torch.load(ckpt_dir / f"{variant}.pt", map_location="cuda", weights_only=True)
    model_kw = {k: v for k, v in ckpt["config"].items() if k not in ("shuffle", "fp_weight")}
    adapter = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **model_kw).cuda().eval()
    adapter.load_state_dict(ckpt["model"])

    extra_adapters = {}
    for pt_file in sorted(ckpt_dir.glob("*.pt")):
        vname = pt_file.stem
        if vname == variant:
            continue
        c_alt = torch.load(pt_file, map_location="cuda", weights_only=True)
        kw_alt = {k: v for k, v in c_alt["config"].items() if k not in ("shuffle", "fp_weight")}
        m_alt = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **kw_alt).cuda().eval()
        m_alt.load_state_dict(c_alt["model"])
        extra_adapters[vname] = m_alt

    feat_shard = out_shard.with_suffix(".feats.pt")
    feat_list = list(torch.load(feat_shard, map_location="cpu", weights_only=False)) if feat_shard.is_file() else []
    if len(feat_list) != len(done):
        done = []
        feat_list = []
        if out_shard.is_file():
            out_shard.unlink()

    todo = rows[len(done) :]
    batch_pf = 8
    with out_shard.open("a", encoding="utf-8") as stream:
        for b_start in range(0, len(todo), batch_pf):
            sub = todo[b_start : b_start + batch_pf]
            rgbs = load_batch_parallel(sub, canon_mode=canon_mode)
            for j, (row, rgb) in enumerate(zip(sub, rgbs)):
                t0 = time.monotonic()
                s_base, vo_f, va_f = scorer.score_and_extract(rgb, fps=3.0, need_vo=True, need_va=True)
                vo_gpu = vo_f.to("cuda", dtype=torch.float32)
                va_gpu = va_f.to("cuda", dtype=torch.float32)
                sb_gpu = torch.tensor(s_base, device="cuda")
                with torch.inference_mode():
                    res = adapter(vo_gpu, va_gpu, sb_gpu)
                    s_final = float(res["s_final"].item())
                    z_temp = float(res["z_temp"].item())
                    gate = float(res["gate"].item())
                    alt_scores = {
                        vn: round(float(ma(vo_gpu, va_gpu, sb_gpu)["s_final"].item()), 6)
                        for vn, ma in extra_adapters.items()
                    }
                feat_list.append(
                    dict(
                        video_id=row["video_id"],
                        generator=row["generator"],
                        label=int(row["label"]),
                        video_sha256=row["video_sha256"],
                        s_base=float(s_base),
                        vo_feat=vo_f.to(dtype=torch.float16).cpu(),
                        va_feat=va_f.to(dtype=torch.float16).cpu(),
                    )
                )
                rec = dict(
                    video_id=row["video_id"],
                    generator=row["generator"],
                    label=int(row["label"]),
                    video_sha256=row["video_sha256"],
                    score=s_final,
                    s_base=s_base,
                    z_temp=z_temp,
                    gate=gate,
                    alt_scores=alt_scores,
                    seconds=round(time.monotonic() - t0, 4),
                )
                stream.write(json.dumps(rec, allow_nan=False) + "\n")
                stream.flush()
                done_now = len(done) + b_start + j + 1
                if done_now % 64 == 0 or done_now == len(rows):
                    torch.save(feat_list, feat_shard)
                    emit("shard_progress", shard=out_shard.name, done=done_now, total=len(rows))
    torch.save(feat_list, feat_shard)


def find_idle_gpus(max_used_mib: int = 1200) -> list[tuple[int, str]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    cand = []
    for line in out.strip().splitlines():
        i_s, u_s, m_s, ut_s = [x.strip() for x in line.split(",")]
        if int(m_s) <= max_used_mib and int(ut_s) <= 5:
            cand.append((int(i_s), u_s))
    return cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="lambda2")
    ap.add_argument("--variant", default="VoVa_Full_fp075")
    ap.add_argument("--worker-range", nargs=2, type=int)
    ap.add_argument("--shard-file", type=Path)
    args = ap.parse_args()

    if args.worker_range is not None:
        run_worker_shard(args.backbone, args.variant, args.worker_range[0], args.worker_range[1], args.shard_file)
        return

    out_dir = ROOT / f"final_eval_{args.backbone}_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_path = out_dir / "predictions_png.jsonl"

    if not merged_path.is_file() or len(merged_path.read_text().splitlines()) != 3160:
        c1 = dict(find_idle_gpus())
        time.sleep(6)
        c2 = dict(find_idle_gpus())
        idle = [(idx, c2[idx]) for idx in sorted(set(c1) & set(c2))]
        if not idle:
            raise RuntimeError("No idle GPUs available right now!")

        k = len(idle)
        total = 3160
        chunk = math.ceil(total / k)
        procs = []
        shard_files = []
        emit("launching_sharded_eval", num_gpus=k, gpus=[x[0] for x in idle], variant=f"{args.backbone}+{args.variant}")

        for s_i, (g_idx, g_uuid) in enumerate(idle):
            st = s_i * chunk
            ed = min(total, (s_i + 1) * chunk)
            sf = out_dir / f".part_{s_i}_of_{k}.jsonl"
            lf = out_dir / f"part_{s_i}_gpu{g_idx}.log"
            shard_files.append((sf, ed - st))
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=g_uuid,
                HF_HUB_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="4",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            cmd = [
                PYTHON, "-Bu", str(Path(__file__).resolve()),
                "--backbone", args.backbone,
                "--variant", args.variant,
                "--worker-range", str(st), str(ed),
                "--shard-file", str(sf),
            ]
            stream = lf.open("ab")
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
            procs.append((p, stream, g_idx))

        codes = []
        for p, stream, g_idx in procs:
            c = p.wait()
            stream.close()
            codes.append((g_idx, c))
        if any(c != 0 for _, c in codes):
            raise RuntimeError(f"Shard worker failed: {codes}")

        all_lines = []
        all_feats = []
        for sf, exp_n in shard_files:
            ls = [l for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert len(ls) == exp_n, f"Expected {exp_n} in {sf}, got {len(ls)}"
            all_lines.extend(ls)
            fs = torch.load(sf.with_suffix(".feats.pt"), map_location="cpu", weights_only=False)
            assert len(fs) == exp_n
            all_feats.extend(fs)
        assert len(all_lines) == 3160 and len(all_feats) == 3160
        torch.save(all_feats, out_dir / "bench_lambda2_feats.pt")
        tmp = merged_path.with_suffix(".tmp")
        tmp.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
        tmp.replace(merged_path)

    d = em.load(str(merged_path), thr=0.0)
    res = em.evaluate(d)
    em.write(res, str(out_dir), "predictions_png")
    em.show(res, f"{args.backbone}+{args.variant}:predictions_png")

    raw_rows = [json.loads(l) for l in merged_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if raw_rows and "alt_scores" in raw_rows[0]:
        abl_summary = {args.variant: res["paired_macro"]}
        # Evaluate Base s_base and all alt_scores
        base_p = out_dir / "predictions_lambda2_Base.jsonl"
        base_p.write_text(
            "\n".join(
                json.dumps(
                    {
                        "video_id": r["video_id"],
                        "generator": r["generator"],
                        "label": r["label"],
                        "video_sha256": r["video_sha256"],
                        "score": r["s_base"],
                    }
                )
                for r in raw_rows
            )
            + "\n",
            encoding="utf-8",
        )
        b_res = em.evaluate(em.load(str(base_p), thr=0.0))
        em.write(b_res, str(out_dir), "predictions_lambda2_Base")
        abl_summary["lambda2_Base"] = b_res["paired_macro"]
        for vn in sorted(raw_rows[0]["alt_scores"].keys()):
            vp = out_dir / f"predictions_{vn}.jsonl"
            vp.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "video_id": r["video_id"],
                            "generator": r["generator"],
                            "label": r["label"],
                            "video_sha256": r["video_sha256"],
                            "score": r["alt_scores"][vn],
                        }
                    )
                    for r in raw_rows
                )
                + "\n",
                encoding="utf-8",
            )
            vd = em.load(str(vp), thr=0.0)
            vr = em.evaluate(vd)
            em.write(vr, str(out_dir), f"predictions_{vn}")
            abl_summary[vn] = vr["paired_macro"]
            if vn == "VoVa_NoGate" and E0_PRED_PATH.is_file():
                e0 = em.load(str(E0_PRED_PATH), thr=0.0)
                write_json(out_dir / "predictions_VoVa_NoGate_vs_Skyra_E0_bootstrap.json", em.bootstrap(vd, e0, n=2000, seed=42))
        write_json(out_dir / "ablation_vif_bench_summary.json", abl_summary)

    if E0_PRED_PATH.is_file():
        e0 = em.load(str(E0_PRED_PATH), thr=0.0)
        ci = em.bootstrap(d, e0, n=2000, seed=42)
        write_json(out_dir / "predictions_png_vs_Skyra_E0_bootstrap.json", ci)
    if L0_HIST_PATH.is_file():
        l0 = em.load(str(L0_HIST_PATH), thr=0.0)
        ci0 = em.bootstrap(d, l0, n=2000, seed=42)
        write_json(out_dir / "predictions_png_vs_lambda0_bootstrap.json", ci0)

    (out_dir / "COMPLETE.ok").write_text("done\n")
    emit("sharded_eval_complete", acc=round(100 * res["paired_macro"]["acc"], 2), f1=round(100 * res["paired_macro"]["f1"], 2))


if __name__ == "__main__":
    main()
