"""Score Skyra-RL on GenVideo-Val (/data/datasets/GenVideo-Val) using exact official Skyra prompt,
256p 16-frame uniform sampling (Skyra Section 5.1), and shared_answer_prefix log-odds rescoring.
Supports sharding (--shard-id / --num-shards) and resumable JSONL output.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import argparse
import inspect
import json
import math
from pathlib import Path
import re
import sys
from textwrap import dedent

import cv2
from PIL import Image

SOURCE = Path("/data/dualdet/new/skyra_g0_temporal_20261118_v001")
V7_DIR = Path("/data/dualdet/new/skyra_v7_20261202")
OUT_DIR = V7_DIR / "genvideo"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(V7_DIR))

from genvideo_io import decode_video_16f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=str(OUT_DIR / "genvideo_val_manifest.json"))
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--tag", type=str, default="val")
    args = ap.parse_args()

    import official_model_engine as official
    from qwen_vl_utils import process_vision_info
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor

    engine = official.ModelEngine.__new__(official.ModelEngine)
    model = str(SOURCE / "weights/Skyra-RL")
    engine.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    tok = engine.processor.tokenizer
    fake_id = tok.encode("Fake", add_special_tokens=False)[0]
    real_id = tok.encode("Real", add_special_tokens=False)[0]

    all_rows = json.loads(Path(args.manifest).read_text())
    rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard_id]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suf = f"_s{args.shard_id}of{args.num_shards}" if args.num_shards > 1 else ""
    gen_path = OUT_DIR / f"skyra_rl_{args.tag}{suf}_gen.jsonl"
    out_path = OUT_DIR / f"skyra_rl_{args.tag}{suf}_rescored.jsonl"

    if out_path.is_file() and len(out_path.read_text().splitlines()) == len(rows):
        print(json.dumps({"event": "skyra_genvideo_cached", "tag": args.tag, "shard": args.shard_id, "n": len(rows)}), flush=True)
        return

    llm = LLM(
        model=model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        limit_mm_per_prompt={"image": 16, "video": 0},
        max_model_len=12288,
        max_num_seqs=4,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        skip_mm_profiling=True,
        mm_processor_cache_gb=0,
        logprobs_mode="processed_logprobs",
        seed=42,
    )

    dummy_paths = [f"f_{i:02d}.png" for i in range(16)]

    def make_req(row):
        bgrs, times = decode_video_16f(row["video_path"])
        pils = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in bgrs]
        # Build exact official interleaved prompt matching official_model_engine.ModelEngine.run_inference
        user_prompt = engine.build_user_prompt(dummy_paths, times)
        user_content = []
        pil_iter = iter(pils)
        text_parts = re.split(r"<image>", user_prompt)
        for i, text_part in enumerate(text_parts):
            if text_part.strip():
                user_content.append({"type": "text", "text": text_part})
            if i < len(text_parts) - 1:
                user_content.append(
                    {
                        "type": "image",
                        "image": next(pil_iter),
                        "min_pixels": 224 * 224,
                        "max_pixels": 1280 * 28 * 28,
                    }
                )
        messages = [
            {"role": "system", "content": official.SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt_text = engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        return {
            "prompt": prompt_text,
            "multi_modal_data": {"image": image_inputs},
            "mm_processor_kwargs": video_kwargs,
        }

    # Verify prompt format matches official.ModelEngine.run_inference by inspecting one sample
    saved = [json.loads(l) for l in gen_path.read_text().splitlines() if l.strip()] if gen_path.is_file() else []
    if len(saved) < len(rows):
        gen_params = SamplingParams(temperature=0, max_tokens=1024, seed=42)
        with gen_path.open("a", encoding="utf-8") as f:
            for start in range(len(saved), len(rows), 32):
                chunk = rows[start : start + 32]
                reqs = [make_req(r) for r in chunk]
                outs = llm.generate(reqs, sampling_params=gen_params, use_tqdm=False)
                for r, o in zip(chunk, outs):
                    txt = o.outputs[0].text
                    m = re.search(r"<answer>\s*(fake|real)", txt, re.I)
                    ans = m.group(1).capitalize() if m else "Real"
                    rec = {
                        "video_id": r["video_id"],
                        "generator": r["generator"],
                        "label": int(r["label"]),
                        "video_sha256": r["video_sha256"],
                        "answer": ans,
                        "response": txt,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    saved.append(rec)
                print(
                    json.dumps(
                        {
                            "event": "skyra_genvideo_gen",
                            "tag": args.tag,
                            "shard": args.shard_id,
                            "done": len(saved),
                            "total": len(rows),
                        }
                    ),
                    flush=True,
                )

    prev = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()] if out_path.is_file() else []
    rescore_params = SamplingParams(temperature=0, max_tokens=1, logprobs=2, allowed_token_ids=[fake_id, real_id])
    with out_path.open("a", encoding="utf-8") as f:
        for start in range(len(prev), len(rows), 32):
            sub_r = rows[start : start + 32]
            sub_e = saved[start : start + 32]
            reqs, methods = [], []
            for r, e in zip(sub_r, sub_e):
                req = make_req(r)
                m = re.search(r"<answer>\s*(fake|real)", e["response"], re.I)
                if m:
                    reason = e["response"][: m.start(1)]
                    methods.append("shared_answer_prefix")
                else:
                    reason = e["response"] + "\n<answer>"
                    methods.append("appended_answer_prefix")
                p_ids = tok.encode(req.pop("prompt"), add_special_tokens=False)
                r_ids = tok.encode(reason, add_special_tokens=False)
                req["prompt_token_ids"] = p_ids + r_ids
                reqs.append(req)
            outs = llm.generate(reqs, sampling_params=rescore_params, use_tqdm=False)
            for e, o, meth in zip(sub_e, outs, methods):
                probs = o.outputs[0].logprobs[0]
                sc = float(probs[fake_id].logprob - probs[real_id].logprob)
                assert math.isfinite(sc)
                rec = dict(e, score=sc, score_method=meth)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            print(
                json.dumps(
                    {
                        "event": "skyra_genvideo_rescore",
                        "tag": args.tag,
                        "shard": args.shard_id,
                        "done": min(len(rows), start + 32),
                        "total": len(rows),
                    }
                ),
                flush=True,
            )

    print(json.dumps({"event": "skyra_genvideo_complete", "tag": args.tag, "shard": args.shard_id}), flush=True)


if __name__ == "__main__":
    main()
