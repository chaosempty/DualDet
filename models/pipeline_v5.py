"""v5 Unified Pipeline: Canonicalizer Verification, Dual-Tower (Vo+Va) Caching, Asymmetric D3 Training, & Bench Eval.

Phases:
  --phase verify_canon : Verify H.264 yuv420p canonicalizer modes on D-dev MP4/PNG + 4:4:4 HD Real probe; save canon_config_v5.json.
  --phase extract      : Cache s_base + T=16 (6x8) frozen Vo AND forensic Va spatial grids for D-dev, D-dev-hdprobe, D-train.
  --phase train_ablate : Train VoVaDebiasedD3Adapter (with fp_weight sweep on D-dev + 6 ablations), save dev_ablation_summary.json.
  --phase eval_bench   : (Requires FROZEN_DECISION_v5.json) Evaluate frozen model on ViF-Bench (PNG bench_v4 or MP4 test_v001 + robust).
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import argparse
from collections import defaultdict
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
sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, "/data/dualdet/ai/paired_contrastive_G_v001/src")

from canon_io_v5 import load_batch_parallel, load_frames_v5
from vova_d3_adapter import VoVaDebiasedD3Adapter, asymmetric_detection_loss, supcon_loss
import eval_metrics as em

OLD_DEEP = Path("/data/dualdet/ai/deepvrm_video_v001")
BASE_MODEL = OLD_DEEP / "models/Qwen2.5-VL-7B-Instruct"
STAGE1_ADAPTER = OLD_DEEP / "runs/full_D_stage1_v001_attempt01/adapter"
LAMBDA0_CKPT = Path("/data/dualdet/new/real_fp_penalty_control_gpu0_20261125_v001/train/checkpoint_001637")
MP4_BENCH_MANIFEST = Path("/data/dualdet/ai/contrastive_full_FG/manifests/test_v001.json")
E0_PRED_PATH = Path("/data/dualdet/new/skyra_tsr_v3_20261126/E0/predictions.jsonl")
L0_HIST_PATH = Path("/data/dualdet/new/real_fp_penalty_control_gpu0_20261125_v001/vif_bench/predictions.jsonl")

PROMPT = "Is this video real or fake? Answer only real or fake."
MAX_PIXELS = 131072
MIN_PIXELS = 56 * 56
GRID_HW = (6, 8)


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


class DualTowerScorer:
    """Scores s_base via MLLM and extracts T=16 (6x8) grids from BOTH frozen Vo (model.visual) & Va (visual_low_level)."""

    def __init__(self, backbone_name: str):
        from transformers import AutoProcessor
        from peft import PeftModel
        from DeepVRMVideo.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as Deep

        ckpt = (
            LAMBDA0_CKPT / "adapter/stage2"
            if backbone_name == "lambda0"
            else ROOT / "lambda2/final/adapter/stage2"
        )
        if not (ckpt / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Missing stage2 adapter: {ckpt}")

        self.backbone_name = backbone_name
        self.processor = AutoProcessor.from_pretrained(
            str(BASE_MODEL), local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
        )
        self.processor.video_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
        self.processor.video_processor.do_sample_frames = False
        self.processor.image_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}

        model = Deep.from_pretrained(
            str(BASE_MODEL), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        model.model.visual_low_level.load_state_dict(model.model.visual.state_dict(), strict=True)
        model = PeftModel.from_pretrained(model, str(STAGE1_ADAPTER), adapter_name="stage1", is_trainable=False)
        model.load_adapter(str(ckpt), adapter_name="stage2", is_trainable=False, autocast_adapter_dtype=False)
        model.base_model.set_adapter(["stage1", "stage2"])
        model.eval().to("cuda")
        self.model = model
        self.vo_tower = model.base_model.model.model.visual
        self.va_tower = model.base_model.model.model.visual_low_level

        msg = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT}]}]
        self.prefix = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        self.tok = self.processor.tokenizer
        self.real_id = self.tok.encode("real", add_special_tokens=False)[0]
        self.fake_id = self.tok.encode("fake", add_special_tokens=False)[0]
        self.eos_id = self.tok.eos_token_id

    @torch.inference_mode()
    def score_only(self, rgb_frames: list, fps: float = 3.0) -> float:
        arr = np.stack(rgb_frames)
        inp = self.processor(text=[self.prefix], videos=[arr], fps=fps, return_tensors="pt")
        batch = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in inp.items()}
        pref = self.model(**batch, logits_to_keep=1, use_cache=True)
        first = pref.logits[0, -1].float().log_softmax(-1)
        cache = pref.past_key_values
        cache.batch_repeat_interleave(2)
        n = batch["input_ids"].shape[1]
        pos = (n + pref.rope_deltas).view(1, 1, 1).expand(3, 2, 1)
        sec = self.model(
            input_ids=torch.tensor([[self.real_id], [self.fake_id]], device="cuda"),
            past_key_values=cache,
            position_ids=pos,
            attention_mask=torch.ones(2, n + 1, dtype=torch.long, device="cuda"),
            cache_position=torch.tensor([n], device="cuda"),
            use_cache=True,
            logits_to_keep=1,
        )
        eos = sec.logits[:, -1].float().log_softmax(-1)[:, self.eos_id]
        s_base = float((first[self.fake_id] + eos[1]) - (first[self.real_id] + eos[0]))
        del pref, sec, cache, batch
        return s_base

    @torch.inference_mode()
    def score_and_extract(self, rgb_frames: list, fps: float = 3.0, need_vo: bool = True, need_va: bool = True):
        s_base = self.score_only(rgb_frames, fps=fps)
        im_inp = self.processor.image_processor(images=rgb_frames, return_tensors="pt")
        pv = im_inp["pixel_values"].to("cuda", dtype=self.va_tower.dtype)
        thw = im_inp["image_grid_thw"].to("cuda")
        hm, wm = int(thw[0, 1]) // 2, int(thw[0, 2]) // 2

        vo_feat = va_feat = None
        if need_vo:
            tok_o = self.vo_tower(pv, grid_thw=thw)
            grid_o = tok_o.view(16, hm, wm, -1).permute(0, 3, 1, 2).float()
            pool_o = F.adaptive_avg_pool2d(grid_o, GRID_HW).permute(0, 2, 3, 1).contiguous()
            vo_feat = pool_o.view(16, GRID_HW[0] * GRID_HW[1], -1).to(torch.float16).cpu()
            del tok_o, grid_o, pool_o
        if need_va:
            tok_a = self.va_tower(pv, grid_thw=thw)
            grid_a = tok_a.view(16, hm, wm, -1).permute(0, 3, 1, 2).float()
            pool_a = F.adaptive_avg_pool2d(grid_a, GRID_HW).permute(0, 2, 3, 1).contiguous()
            va_feat = pool_a.view(16, GRID_HW[0] * GRID_HW[1], -1).to(torch.float16).cpu()
            del tok_a, grid_a, pool_a
        del pv, thw
        return s_base, vo_feat, va_feat


def run_verify_canon():
    """Verify on D-dev ONLY (zero test-set access!) that H.264 yuv420p canonicalization restores MP4 specificity & kills 4:4:4 HD false positives."""
    dev_rows = json.loads((V4_DIR / "dev_v4.json").read_text())
    real_with_mp4 = [r for r in dev_rows if r["label"] == 0 and r.get("mp4_path")][:60]
    fake_with_mp4 = [r for r in dev_rows if r["label"] == 1 and r.get("mp4_path")][:60]
    sample_rows = real_with_mp4 + fake_with_mp4

    scorer = DualTowerScorer("lambda0")

    # Ground-truth MP4 scores on D-dev
    mp4_scores = []
    for r in sample_rows:
        cap = cv2.VideoCapture(r["mp4_path"])
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(0, cnt - 1, 16).round().astype(int).tolist()
        rgb = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, f = cap.read()
            assert ok
            rgb.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        mp4_scores.append(scorer.score_only(rgb, fps=3.0))
    mp4_scores = np.array(mp4_scores)
    labels = np.array([r["label"] for r in sample_rows])

    modes = ["none", "dup5_crf23", "intra_crf23", "gop4_crf22"]
    results = {
        "mp4_ref": dict(
            real_fpr=round(float(np.mean(mp4_scores[labels == 0] > 0)), 4),
            fake_rec=round(float(np.mean(mp4_scores[labels == 1] > 0)), 4),
        )
    }

    best_mode, best_obj = "dup5_crf23", 1e9
    for m in modes:
        rgbs = load_batch_parallel(sample_rows, canon_mode=m)
        scs = np.array([scorer.score_only(rgb, fps=3.0) for rgb in rgbs])
        hd_rgbs = load_batch_parallel(real_with_mp4, canon_mode=m, hd_probe=True)
        hd_scs = np.array([scorer.score_only(rgb, fps=3.0) for rgb in hd_rgbs])

        real_fpr = float(np.mean(scs[labels == 0] > 0))
        fake_rec = float(np.mean(scs[labels == 1] > 0))
        hd_fpr = float(np.mean(hd_scs > 0))
        med_diff = float(np.median(np.abs(scs - mp4_scores)))
        results[m] = dict(
            real_fpr=round(real_fpr, 4),
            fake_rec=round(fake_rec, 4),
            hd_444_probe_fpr=round(hd_fpr, 4),
            median_abs_diff_vs_mp4=round(med_diff, 4),
        )
        emit("canon_mode_eval", mode=m, **results[m])
        if m != "none":
            # Minimize HD-probe FPR + Real FPR + 0.02*med_diff while preserving Fake recall
            obj = 1.5 * hd_fpr + 1.0 * real_fpr - 0.5 * fake_rec + 0.01 * med_diff
            if obj < best_obj:
                best_obj = obj
                best_mode = m

    out = dict(selected_canon_mode=best_mode, details=results)
    write_json(ROOT / "canon_config_v5.json", out)
    emit("canon_selected", selected=best_mode)


def select_train_subset(train_rows: list, max_pairs: int = 2300) -> list:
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
    quota = max(0, max_pairs - len(new_pids))
    n_i2v = min(len(old_i2v), round(quota * 0.55))
    chosen = new_pids + old_i2v[:n_i2v] + old_t2v[: quota - n_i2v]
    rng.shuffle(chosen)
    return [r for pid in chosen for r in sorted(by_pair[pid], key=lambda x: x["label"])]


def _shard_valid(shard_path: Path, chunk: list) -> bool:
    if not shard_path.is_file():
        return False
    try:
        saved = torch.load(shard_path, map_location="cpu", weights_only=False)
        return len(saved["video_sha256"]) == len(chunk) and saved["video_sha256"] == [r["video_sha256"] for r in chunk]
    except Exception:
        return False


def extract_split(
    scorer: DualTowerScorer,
    split_name: str,
    rows: list,
    cache_dir: Path,
    canon_mode: str,
    train_aug: bool = False,
    hd_probe: bool = False,
    reverse: bool = False,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_size = 64
    n_shards = math.ceil(len(rows) / shard_size)
    indices = range(n_shards - 1, -1, -1) if reverse else range(n_shards)

    def _do_shard(s_idx: int, ignore_claim: bool = False):
        shard_path = cache_dir / f"{split_name}_shard_{s_idx:04d}.pt"
        claim_path = cache_dir / f"{split_name}_shard_{s_idx:04d}.claim"
        start = s_idx * shard_size
        chunk = rows[start : min(len(rows), start + shard_size)]
        if _shard_valid(shard_path, chunk):
            return
        if not ignore_claim and claim_path.is_file():
            try:
                if (time.time() - claim_path.stat().st_mtime) < 480:
                    return
            except OSError:
                pass
        try:
            claim_path.write_text(f"{os.getpid()}\n")
        except OSError:
            pass

        t0 = time.monotonic()
        rgbs = load_batch_parallel(chunk, canon_mode=canon_mode, train_aug=train_aug, hd_probe=hd_probe)
        s_bases, vo_list, va_list, labels, gens, vids, pids, shas = [], [], [], [], [], [], [], []
        for r, rgb in zip(chunk, rgbs):
            sb, vo, va = scorer.score_and_extract(rgb, fps=3.0)
            s_bases.append(sb)
            vo_list.append(vo)
            va_list.append(va)
            labels.append(int(r["label"]))
            gens.append(r["generator"])
            vids.append(r["video_id"])
            pids.append(r.get("pair_id", r["video_id"]))
            shas.append(r["video_sha256"])

        payload = dict(
            s_base=torch.tensor(s_bases, dtype=torch.float32),
            vo_feat=torch.stack(vo_list, dim=0),
            va_feat=torch.stack(va_list, dim=0),
            label=torch.tensor(labels, dtype=torch.long),
            generator=gens,
            video_id=vids,
            pair_id=pids,
            video_sha256=shas,
        )
        tmp = cache_dir / f"{split_name}_shard_{s_idx:04d}.{os.getpid()}.tmp"
        torch.save(payload, tmp)
        if not _shard_valid(shard_path, chunk):
            tmp.replace(shard_path)
        else:
            tmp.unlink(missing_ok=True)
        claim_path.unlink(missing_ok=True)
        emit(
            "extracted_shard",
            backbone=scorer.backbone_name,
            split=split_name,
            shard=s_idx + 1,
            total_shards=n_shards,
            reverse=reverse,
            seconds=round(time.monotonic() - t0, 1),
        )

    for s_idx in indices:
        _do_shard(s_idx, ignore_claim=False)

    if not reverse:
        for s_idx in range(n_shards):
            shard_path = cache_dir / f"{split_name}_shard_{s_idx:04d}.pt"
            claim_path = cache_dir / f"{split_name}_shard_{s_idx:04d}.claim"
            start = s_idx * shard_size
            chunk = rows[start : min(len(rows), start + shard_size)]
            waited = 0
            while not _shard_valid(shard_path, chunk) and claim_path.is_file() and waited < 420:
                time.sleep(5)
                waited += 5
            if not _shard_valid(shard_path, chunk):
                _do_shard(s_idx, ignore_claim=True)


def load_cached_split(cache_dir: Path, split_name: str) -> dict:
    shards = sorted(cache_dir.glob(f"{split_name}_shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"Missing shards for {split_name} in {cache_dir}")
    items = [torch.load(p, map_location="cpu", weights_only=False) for p in shards]
    return dict(
        s_base=torch.cat([x["s_base"] for x in items], dim=0),
        vo_feat=torch.cat([x["vo_feat"] for x in items], dim=0),
        va_feat=torch.cat([x["va_feat"] for x in items], dim=0),
        label=torch.cat([x["label"] for x in items], dim=0),
        generator=[g for x in items for g in x["generator"]],
        video_id=[v for x in items for v in x["video_id"]],
        pair_id=[p for x in items for p in x["pair_id"]],
        video_sha256=[s for x in items for s in x["video_sha256"]],
    )


def eval_dev(dev_data: dict, scores: np.ndarray, hd_scores: np.ndarray) -> dict:
    d = dict(real={}, fake=defaultdict(dict), has_score=True, errors=0, n=len(scores))
    for i, sc in enumerate(scores):
        pid = dev_data["pair_id"][i]
        if int(dev_data["label"][i]) == 0:
            d["real"][pid] = (float(sc), int(sc > 0.0))
        else:
            d["fake"][dev_data["generator"][i]][pid] = (float(sc), int(sc > 0.0))
    per = {}
    for g, fmap in sorted(d["fake"].items()):
        ys, ps, ss = [], [], []
        for pid, (sf, pf) in fmap.items():
            sr, pr = d["real"][pid]
            ys += [0, 1]
            ps += [pr, pf]
            ss += [sr, sf]
        m = em.cls_metrics(ys, ps)
        m.update(em.rank_metrics(ys, ss))
        per[g] = m
    keys = ["acc", "recall", "specificity", "fpr", "f1", "macro_f1", "auroc", "ap"]
    macro = {k: float(np.mean([per[g][k] for g in per])) for k in keys}
    i2v_gens = [g for g in per if "I2V" in g or g.endswith("-I")]
    t2v_gens = [g for g in per if g not in i2v_gens]
    return dict(
        paired_macro=macro,
        i2v_recall=float(np.mean([per[g]["recall"] for g in i2v_gens])) if i2v_gens else 0.0,
        t2v_recall=float(np.mean([per[g]["recall"] for g in t2v_gens])) if t2v_gens else 0.0,
        hd_probe_fpr=float(np.mean(hd_scores > 0.0)),
        hd_probe_fp_count=int(np.sum(hd_scores > 0.0)),
        hd_probe_total=int(len(hd_scores)),
        per_generator={g: {k: per[g][k] for k in keys} for g in per},
    )


def train_and_ablate(backbone_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = ROOT / f"cache_{backbone_name}"
    tr = load_cached_split(cache_dir, "train")
    dv = load_cached_split(cache_dir, "dev")
    hd = load_cached_split(cache_dir, "dev_hdprobe")

    out_dir = ROOT / f"track_a_{backbone_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    base_res = eval_dev(dv, dv["s_base"].numpy(), hd["s_base"].numpy())
    summary[f"{backbone_name}_Base"] = base_res
    emit(
        "ablation_eval",
        variant=f"{backbone_name}_Base",
        acc=round(100 * base_res["paired_macro"]["acc"], 2),
        rec=round(100 * base_res["paired_macro"]["recall"], 2),
        spec=round(100 * base_res["paired_macro"]["specificity"], 2),
        f1=round(100 * base_res["paired_macro"]["f1"], 2),
        hd_fpr=round(100 * base_res["hd_probe_fpr"], 2),
    )

    variants = {
        "VoVa_Full_fp040": dict(mode="vova", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=0.40, shuffle=False),
        "VoVa_Full_fp075": dict(mode="vova", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=0.75, shuffle=False),
        "VoVa_Full_fp115": dict(mode="vova", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=1.15, shuffle=False),
        "VoVa_Full_fp160": dict(mode="vova", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=1.60, shuffle=False),
        "VoOnly_D3_fp075": dict(mode="vo_only", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=0.75, shuffle=False),
        "VoOnly_D3_fp115": dict(mode="vo_only", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=1.15, shuffle=False),
        "VaOnly_D3_fp075": dict(mode="va_only", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=0.75, shuffle=False),
        "VoVa_Shuffled": dict(mode="vova", use_second_order=True, use_anchor=True, use_gate=True, fp_weight=0.75, shuffle=True),
        "VoVa_1stOrderOnly": dict(mode="vova", use_second_order=False, use_anchor=True, use_gate=True, fp_weight=0.75, shuffle=False),
        "VoVa_NoAnchor": dict(mode="vova", use_second_order=True, use_anchor=False, use_gate=True, fp_weight=0.75, shuffle=False),
        "VoVa_NoGate": dict(mode="vova", use_second_order=True, use_anchor=True, use_gate=False, fp_weight=0.75, shuffle=False),
    }

    n_train = len(tr["label"])
    batch_size = 64
    epochs = 20

    for name, cfg in variants.items():
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        shuffle_mode = cfg["shuffle"]
        fp_w = cfg["fp_weight"]
        model_kw = {k: v for k, v in cfg.items() if k not in ("shuffle", "fp_weight")}

        model = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **model_kw).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1.5e-3)
        total_steps = epochs * math.ceil(n_train / batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

        gen_rng = torch.Generator().manual_seed(42)
        model.train()
        for _ in range(epochs):
            order = torch.randperm(n_train, generator=gen_rng)
            for st in range(0, n_train, batch_size):
                idx = order[st : st + batch_size]
                if len(idx) < 4:
                    continue
                vo_b = tr["vo_feat"][idx].to(device, dtype=torch.float32)
                va_b = tr["va_feat"][idx].to(device, dtype=torch.float32)
                s_b = tr["s_base"][idx].to(device)
                y_b = tr["label"][idx].to(device)
                perm = None
                if shuffle_mode:
                    perm = torch.stack([torch.randperm(vo_b.shape[1], generator=gen_rng) for _ in range(len(idx))]).to(device)
                out = model(vo_b, va_b, s_b, perm=perm)
                loss_final = asymmetric_detection_loss(out["s_final"], y_b, fp_weight=fp_w, real_margin=0.8)
                loss_temp = asymmetric_detection_loss(out["z_raw"], y_b, fp_weight=0.5 * fp_w, real_margin=0.5)
                loss_con = supcon_loss(out["con_emb"], y_b)
                loss = loss_final + 0.20 * loss_temp + 0.10 * loss_con
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

        model.eval()
        torch.save({"model": model.state_dict(), "config": cfg, "backbone": backbone_name}, out_dir / f"{name}.pt")

        def _infer(split_d):
            preds = []
            with torch.inference_mode():
                for st in range(0, len(split_d["s_base"]), batch_size):
                    vo_b = split_d["vo_feat"][st : st + batch_size].to(device, dtype=torch.float32)
                    va_b = split_d["va_feat"][st : st + batch_size].to(device, dtype=torch.float32)
                    s_b = split_d["s_base"][st : st + batch_size].to(device)
                    shas = split_d["video_sha256"][st : st + batch_size]
                    perm = None
                    if shuffle_mode:
                        perm = torch.stack(
                            [torch.randperm(vo_b.shape[1], generator=torch.Generator().manual_seed(int(x[:15], 16) ^ 42)) for x in shas]
                        ).to(device)
                    preds.append(model(vo_b, va_b, s_b, perm=perm)["s_final"].cpu().numpy())
            return np.concatenate(preds, axis=0)

        res = eval_dev(dv, _infer(dv), _infer(hd))
        summary[name] = res
        emit(
            "ablation_eval",
            variant=name,
            acc=round(100 * res["paired_macro"]["acc"], 2),
            rec=round(100 * res["paired_macro"]["recall"], 2),
            spec=round(100 * res["paired_macro"]["specificity"], 2),
            f1=round(100 * res["paired_macro"]["f1"], 2),
            auroc=round(100 * res["paired_macro"]["auroc"], 2),
            i2v_rec=round(100 * res["i2v_recall"], 2),
            hd_fpr=round(100 * res["hd_probe_fpr"], 2),
        )

    # Inference-time frame-order shuffle check on trained VoVa_Full_fp075
    ck_ord = torch.load(out_dir / "VoVa_Full_fp075.pt", map_location=device, weights_only=True)
    kw_ord = {k: v for k, v in ck_ord["config"].items() if k not in ("shuffle", "fp_weight")}
    m_ord = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **kw_ord).to(device).eval()
    m_ord.load_state_dict(ck_ord["model"])

    def _infer_shuf(split_d):
        preds = []
        with torch.inference_mode():
            for st in range(0, len(split_d["s_base"]), batch_size):
                vo_b = split_d["vo_feat"][st : st + batch_size].to(device, dtype=torch.float32)
                va_b = split_d["va_feat"][st : st + batch_size].to(device, dtype=torch.float32)
                s_b = split_d["s_base"][st : st + batch_size].to(device)
                shas = split_d["video_sha256"][st : st + batch_size]
                perm = torch.stack(
                    [torch.randperm(vo_b.shape[1], generator=torch.Generator().manual_seed(int(x[:15], 16) ^ 99)) for x in shas]
                ).to(device)
                preds.append(m_ord(vo_b, va_b, s_b, perm=perm)["s_final"].cpu().numpy())
        return np.concatenate(preds, axis=0)

    summary["VoVa_Full_fp075_InferShuffled"] = eval_dev(dv, _infer_shuf(dv), _infer_shuf(hd))
    write_json(out_dir / "dev_ablation_summary.json", summary)
    return summary


def eval_vif_bench(backbone_name: str, adapter_variant: str, source_mode: str = "png", perturb: str = None):
    canon_mode = get_canon_mode()
    rows = json.loads((MP4_BENCH_MANIFEST if source_mode == "mp4" else V4_DIR / "bench_v4.json").read_text())
    out_dir = ROOT / f"final_eval_{backbone_name}_{adapter_variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{source_mode}_{perturb}" if perturb else f"predictions_{source_mode}"
    out_path = out_dir / f"{tag}.jsonl"
    done = [json.loads(l) for l in out_path.read_text().splitlines()] if out_path.is_file() else []
    if len(done) == len(rows):
        return out_path

    scorer = DualTowerScorer(backbone_name)
    adapter = None
    need_vo = need_va = False
    if adapter_variant != "NONE":
        ckpt = torch.load(ROOT / f"track_a_{backbone_name}/{adapter_variant}.pt", map_location="cuda", weights_only=True)
        model_kw = {k: v for k, v in ckpt["config"].items() if k not in ("shuffle", "fp_weight")}
        adapter = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128, **model_kw).cuda().eval()
        adapter.load_state_dict(ckpt["model"])
        need_vo = model_kw.get("mode", "vova") in ("vova", "vo_only")
        need_va = model_kw.get("mode", "vova") in ("vova", "va_only")

    todo = rows[len(done) :]
    batch_pf = 8
    with out_path.open("a", encoding="utf-8") as stream:
        for b_start in range(0, len(todo), batch_pf):
            sub = todo[b_start : b_start + batch_pf]
            rgbs = load_batch_parallel(sub, canon_mode=canon_mode, perturb=perturb)
            for j, (row, rgb) in enumerate(zip(sub, rgbs)):
                idx_global = len(done) + b_start + j + 1
                t0 = time.monotonic()
                if adapter is None:
                    s_base = scorer.score_only(rgb, fps=3.0)
                    s_final, z_temp, gate = s_base, 0.0, 0.0
                else:
                    s_base, vo_f, va_f = scorer.score_and_extract(rgb, fps=3.0, need_vo=need_vo, need_va=need_va)
                    with torch.inference_mode():
                        vo_t = vo_f.to("cuda", dtype=torch.float32) if vo_f is not None else None
                        va_t = va_f.to("cuda", dtype=torch.float32) if va_f is not None else None
                        res = adapter(vo_t, va_t, torch.tensor(s_base, device="cuda"))
                        s_final = float(res["s_final"].item())
                        z_temp = float(res["z_temp"].item())
                        gate = float(res["gate"].item())
                rec = dict(
                    video_id=row["video_id"],
                    generator=row["generator"],
                    label=int(row["label"]),
                    video_sha256=row["video_sha256"],
                    score=s_final,
                    s_base=s_base,
                    z_temp=z_temp,
                    gate=gate,
                    seconds=round(time.monotonic() - t0, 4),
                )
                stream.write(json.dumps(rec, allow_nan=False) + "\n")
                stream.flush()
                if idx_global % 64 == 0 or idx_global == len(rows):
                    emit("bench_eval_progress", tag=tag, done=idx_global, total=len(rows))
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["verify_canon", "extract", "train_ablate", "eval_bench"], required=True)
    ap.add_argument("--backbone", choices=["lambda0", "lambda2"], default="lambda0")
    ap.add_argument("--variant", default="VoVa_Full_fp075")
    ap.add_argument("--source-mode", choices=["png", "mp4"], default="png")
    ap.add_argument("--perturb", choices=["jpeg", "noise", "zoom"])
    ap.add_argument("--max-train-pairs", type=int, default=2300)
    ap.add_argument("--reverse-shards", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    if args.phase == "verify_canon":
        run_verify_canon()
    elif args.phase == "extract":
        canon_mode = get_canon_mode()
        scorer = DualTowerScorer(args.backbone)
        cache_dir = ROOT / f"cache_{args.backbone}"
        dev_rows = json.loads((V4_DIR / "dev_v4.json").read_text())
        dev_reals = [r for r in dev_rows if int(r["label"]) == 0]
        train_all = json.loads((V4_DIR / "train_v4.json").read_text())
        train_sub = select_train_subset(train_all, max_pairs=args.max_train_pairs)
        if args.reverse_shards:
            extract_split(scorer, "train", train_sub, cache_dir, canon_mode, train_aug=True, reverse=True)
            extract_split(scorer, "dev_hdprobe", dev_reals, cache_dir, canon_mode, hd_probe=True, reverse=True)
            extract_split(scorer, "dev", dev_rows, cache_dir, canon_mode, reverse=True)
        else:
            extract_split(scorer, "dev", dev_rows, cache_dir, canon_mode, reverse=False)
            extract_split(scorer, "dev_hdprobe", dev_reals, cache_dir, canon_mode, hd_probe=True, reverse=False)
            extract_split(scorer, "train", train_sub, cache_dir, canon_mode, train_aug=True, reverse=False)
    elif args.phase == "train_ablate":
        train_and_ablate(args.backbone)
    elif args.phase == "eval_bench":
        if not (ROOT / "FROZEN_DECISION_v5.json").is_file():
            raise RuntimeError("FROZEN_DECISION_v5.json must be sealed on D-dev before ViF-Bench evaluation!")
        p = eval_vif_bench(args.backbone, args.variant, args.source_mode, args.perturb)
        d = em.load(str(p), thr=0.0)
        res = em.evaluate(d)
        em.write(res, str(p.parent), p.stem)
        em.show(res, f"{args.backbone}+{args.variant}:{p.stem}")
        if not args.perturb and E0_PRED_PATH.is_file():
            e0 = em.load(str(E0_PRED_PATH), thr=0.0)
            ci = em.bootstrap(d, e0, n=2000, seed=42)
            write_json(p.parent / f"{p.stem}_vs_Skyra_E0_bootstrap.json", ci)
        if not args.perturb and L0_HIST_PATH.is_file():
            l0 = em.load(str(L0_HIST_PATH), thr=0.0)
            ci0 = em.bootstrap(d, l0, n=2000, seed=42)
            write_json(p.parent / f"{p.stem}_vs_lambda0_bootstrap.json", ci0)


if __name__ == "__main__":
    main()
