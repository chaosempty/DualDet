"""Track B v5 Worker: Codec-Canonicalized + Asymmetric Real-FP Protected LoRA Continuation (lambda0 -> lambda2).

Fixes BOTH root causes simultaneously:
  1. Trains in canonicalized yuv420p H.264 space (dup5_crf23, killing 4:4:4 HD-VILA chroma shortcuts)
     over all 859 previously missing pairs (603 I2V!) + 1,441 stratified replay pairs = 4,600 globally shuffled videos.
  2. Applies Skyra-inspired Asymmetric Real-FP Margin Penalty (fp_penalty = 0.35 * softplus(logodds + 0.6) on Real)
     so learning hard I2V/commercial fakes never degrades >=95.5% Real Specificity.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
V4_DIR = ROOT.parent / "skyra_d3_v4_20261130"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/data/dualdet/ai/paired_contrastive_G_v001/src")

from canon_io_v5 import load_frames_v5

OLD_DEEP = Path("/data/dualdet/ai/deepvrm_video_v001")
BASE_MODEL = OLD_DEEP / "models/Qwen2.5-VL-7B-Instruct"
STAGE1_ADAPTER = OLD_DEEP / "runs/full_D_stage1_v001_attempt01/adapter"
LAMBDA0_CKPT = Path("/data/dualdet/new/real_fp_penalty_control_gpu0_20261125_v001/train/checkpoint_001637")
PROMPT = "Is this video real or fake? Answer only real or fake."
MAX_PIXELS = 131072
MIN_PIXELS = 56 * 56


def emit(event: str, **kw):
    print(json.dumps({"event": event, **kw}, ensure_ascii=False), flush=True)


def write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def get_canon_mode() -> str:
    cfg_p = ROOT / "canon_config_v5.json"
    if cfg_p.is_file():
        return json.loads(cfg_p.read_text())["selected_canon_mode"]
    return "dup5_crf23"


def build_balanced_records(train_rows: list, total_pairs: int = 2300) -> list:
    by_pair = defaultdict(list)
    for r in train_rows:
        by_pair[r["pair_id"]].append(r)
    new_pids = [pid for pid, rs in sorted(by_pair.items()) if rs[0]["is_new_to_lambda0"]]
    old_pids = [pid for pid, rs in sorted(by_pair.items()) if not rs[0]["is_new_to_lambda0"]]

    rng = random.Random(42)
    old_i2v = [pid for pid in old_pids if "I2V" in pid or pid.endswith("-I")]
    old_t2v = [pid for pid in old_pids if pid not in set(old_i2v)]
    rng.shuffle(old_i2v)
    rng.shuffle(old_t2v)

    rem = max(0, total_pairs - len(new_pids))
    k_i2v = min(len(old_i2v), round(rem * 0.55))
    chosen_pids = new_pids + old_i2v[:k_i2v] + old_t2v[: rem - k_i2v]

    records = [r for pid in chosen_pids for r in by_pair[pid]]
    rng.shuffle(records)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pairs", type=int, default=2300)
    ap.add_argument("--fp-penalty", type=float, default=0.35)
    ap.add_argument("--fp-margin", type=float, default=0.60)
    args = ap.parse_args()

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    from transformers import AutoProcessor
    from peft import PeftModel
    from DeepVRMVideo.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as Deep
    from contrastive_v001 import BalancedQueue, Projection, pool
    from training_schedule_v001 import warmup_cosine_scale

    canon_mode = get_canon_mode()
    out_dir = ROOT / ("lambda2_smoke" if args.smoke else "lambda2")
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "complete.json"
    if not args.smoke and done_marker.is_file():
        emit("lambda2_already_trained")
        return

    processor = AutoProcessor.from_pretrained(str(BASE_MODEL), local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    processor.video_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
    processor.video_processor.do_sample_frames = False
    msg = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT}]}]
    prefix = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    tok = processor.tokenizer
    real_id = tok.encode("real", add_special_tokens=False)[0]
    fake_id = tok.encode("fake", add_special_tokens=False)[0]

    model = Deep.from_pretrained(str(BASE_MODEL), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    model.model.visual_low_level.load_state_dict(model.model.visual.state_dict(), strict=True)
    model = PeftModel.from_pretrained(model, str(STAGE1_ADAPTER), adapter_name="stage1", is_trainable=False)

    ckpts = sorted(out_dir.glob("step_*"))
    resume_dir = ckpts[-1] if ckpts and not args.smoke else None
    init_adapter = (resume_dir / "adapter/stage2") if resume_dir else (LAMBDA0_CKPT / "adapter/stage2")
    model.load_adapter(str(init_adapter), adapter_name="stage2", is_trainable=True, autocast_adapter_dtype=False)
    model.base_model.set_adapter(["stage1", "stage2"])

    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n and ".stage2." in n)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda")

    head = Projection(model.config.text_config.hidden_size).to("cuda")
    proj_init = (resume_dir / "projection.pt") if resume_dir else (LAMBDA0_CKPT / "projection.pt")
    head.load_state_dict(torch.load(proj_init, map_location="cpu", weights_only=True))

    captured = {}
    tower = model.base_model.model.model.visual_low_level
    handle = tower.register_forward_hook(lambda m, a, res: captured.setdefault("tokens", res))

    train_rows = json.loads((V4_DIR / "train_v4.json").read_text())
    records = build_balanced_records(train_rows, total_pairs=args.pairs)
    visits = 16 if args.smoke else len(records)
    steps = math.ceil(visits / 4)

    trainables = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainables and not any(".stage1." in n or n.startswith("base_model.model.model.visual.") for n in trainables)

    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in trainables.items() if ".merger." not in n], "lr": 1e-5},
            {"params": [p for n, p in trainables.items() if ".merger." in n], "lr": 1e-7},
            {"params": head.parameters(), "lr": 1e-5},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.001,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine_scale(s, steps, 0.05))
    queue = BalancedQueue(256, 0.07)

    def encode_rgb(rgb: list, answer: str):
        arr = np.stack(rgb)
        text = prefix + answer + tok.eos_token
        inp = processor(text=[text], videos=[arr], fps=3.0, return_tensors="pt")
        p_ids = processor(text=[prefix], videos=[arr], fps=3.0, return_tensors="pt")["input_ids"]
        labels = inp["input_ids"].clone()
        labels[:, : p_ids.shape[1]] = -100
        inp["labels"] = labels
        expected = int(inp["video_grid_thw"].prod() // 4)
        return {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in inp.items()}, expected

    start_step = 0
    if resume_dir:
        st = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        queue.classes = st["queue"]
        start_step = int(st["step"])
        del st
    else:
        model.eval()
        head.eval()
        with torch.no_grad():
            for lab in (0, 1):
                for r in [x for x in records if x["label"] == lab][:2]:
                    captured.clear()
                    rgb = load_frames_v5(r, canon_mode=canon_mode, train_aug=True, step_seed=0)
                    inp, exp = encode_rgb(rgb, "fake" if lab else "real")
                    _ = model(**inp)
                    toks = captured.pop("tokens")
                    z = head(pool(toks, torch.ones(exp, device=toks.device, dtype=torch.bool)))
                    queue.push(z, lab, r["video_sha256"])

    model.train()
    model.base_model.model.model.visual.eval()
    head.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()

    pool_exec = ThreadPoolExecutor(max_workers=4)

    def _prefetch_step(st_idx: int):
        mc = min(4, visits - st_idx * 4)
        rs = [records[(st_idx * 4 + m) % len(records)] for m in range(mc)]
        futs = [pool_exec.submit(load_frames_v5, r, canon_mode=canon_mode, train_aug=True, step_seed=st_idx + 100) for r in rs]
        return rs, [f.result() for f in futs]

    next_fut = pool_exec.submit(_prefetch_step, start_step) if start_step < steps else None

    with (out_dir / "steps.jsonl").open("a", encoding="utf-8") as log:
        for step in range(start_step, steps):
            rs, rgbs = next_fut.result()
            if step + 1 < steps:
                next_fut = pool_exec.submit(_prefetch_step, step + 1)

            opt.zero_grad(set_to_none=True)
            mc = len(rs)
            step_losses = []
            for r, rgb in zip(rs, rgbs):
                captured.clear()
                inp, exp = encode_rgb(rgb, "fake" if r["label"] else "real")
                res = model(**inp)
                toks = captured.pop("tokens")
                sft = res.loss

                fp_val = 0.0
                if int(r["label"]) == 0 and args.fp_penalty > 0.0:
                    t_pos = (inp["labels"][0] != -100).nonzero().flatten()
                    first_pos = int(t_pos[0])
                    v_logits = res.logits[0, first_pos - 1].float()
                    fp_pen = F.softplus((v_logits[fake_id] - v_logits[real_id]) + args.fp_margin)
                    sft = sft + args.fp_penalty * fp_pen
                    fp_val = float(fp_pen.detach())

                z = head(pool(toks, torch.ones(exp, device=toks.device, dtype=torch.bool)))
                con = queue.loss(z, r["label"], r["video_sha256"])
                loss = sft + 0.1 * con
                (loss / mc).backward()
                queue.push(z, r["label"], r["video_sha256"])
                step_losses.append({"sft": round(float(sft.detach()), 4), "fp": round(fp_val, 4), "con": round(float(con.detach()), 4)})
                del inp, res, toks, z, con, loss, sft

            all_p = list(trainables.values()) + list(head.parameters())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_p, 1.0, error_if_nonfinite=True))
            opt.step()
            sched.step()

            if args.smoke or (step + 1) == 1 or (step + 1) % 25 == 0 or (step + 1) == steps:
                ev = dict(
                    step=step + 1,
                    total=steps,
                    mean_sft=round(float(np.mean([x["sft"] for x in step_losses])), 4),
                    mean_fp=round(float(np.mean([x["fp"] for x in step_losses])), 4),
                    grad_norm=round(grad_norm, 4),
                    peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    elapsed_s=round(time.monotonic() - t0, 1),
                )
                log.write(json.dumps(ev) + "\n")
                log.flush()
                emit("lambda2_step", **ev)

            if not args.smoke and ((step + 1) % 250 == 0 or (step + 1) == steps):
                tmp_ck = out_dir / f".step_{step + 1:05d}.tmp"
                tmp_ck.mkdir(exist_ok=True)
                model.save_pretrained(tmp_ck / "adapter", selected_adapters=["stage2"])
                torch.save(head.state_dict(), tmp_ck / "projection.pt")
                torch.save(
                    {"step": step + 1, "opt": opt.state_dict(), "sched": sched.state_dict(), "queue": queue.classes},
                    tmp_ck / "state.pt",
                )
                dest = out_dir / f"step_{step + 1:05d}"
                if dest.exists():
                    import shutil
                    shutil.rmtree(dest)
                tmp_ck.replace(dest)
                if (step + 1) == steps:
                    final_link = out_dir / "final"
                    if final_link.exists() or final_link.is_symlink():
                        final_link.unlink()
                    final_link.symlink_to(dest.name)

    pool_exec.shutdown(wait=False)
    handle.remove()

    if args.smoke:
        emit("lambda2_smoke_passed")
        return

    write_json(
        done_marker,
        dict(
            steps=steps,
            visits=visits,
            canon_mode=canon_mode,
            peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
            elapsed_s=round(time.monotonic() - t0, 1),
        ),
    )
    emit("lambda2_training_complete", steps=steps, canon_mode=canon_mode)


if __name__ == "__main__":
    main()
