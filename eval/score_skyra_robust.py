"""Score Skyra-RL on perturbed ViF-Bench (jpeg / noise / zoom) using exact canon_io_v5 perturbations
and exact official Skyra prompt + shared_answer_prefix rescoring from skyra_eval.py.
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

from PIL import Image

SOURCE = Path("/data/dualdet/new/skyra_g0_temporal_20261118_v001")
V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
V5_DIR = Path("/data/dualdet/new/skyra_v5_20261201")
OUT_DIR = Path("/data/dualdet/new/skyra_v7_20261202/robustness")
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(V5_DIR))

from canon_io_v5 import load_frames_v5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perturb", choices=["jpeg", "noise", "zoom"], required=True)
    args = ap.parse_args()

    import official_model_engine as official
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor

    source = dedent(inspect.getsource(official.ModelEngine.run_inference))
    prefix, separator, _ = source.partition("    outputs = self.llm.generate(")
    assert separator
    namespace = dict(vars(official))
    exec(prefix + "    return llm_inputs\n", namespace)
    build = namespace["run_inference"]

    engine = official.ModelEngine.__new__(official.ModelEngine)
    model = str(SOURCE / "weights/Skyra-RL")
    engine.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    tok = engine.processor.tokenizer
    fake_id = tok.encode("Fake", add_special_tokens=False)[0]
    real_id = tok.encode("Real", add_special_tokens=False)[0]

    rows = json.loads((V4_DIR / "bench_v4.json").read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_path = OUT_DIR / f"skyra_rl_{args.perturb}_gen.jsonl"
    out_path = OUT_DIR / f"skyra_rl_{args.perturb}_rescored.jsonl"

    if out_path.is_file() and len(out_path.read_text().splitlines()) == len(rows):
        print(json.dumps({"event": "skyra_robust_cached", "perturb": args.perturb, "n": len(rows)}), flush=True)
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
        logprobs_mode="processed_logprobs",
        seed=42,
    )

    def make_req(row):
        folder = Path(row["directory"])
        paths = [str(folder / name) for name in row["frames"]]
        ts_p = folder / "timestamps.txt"
        times = list(map(float, ts_p.read_text().split())) if ts_p.is_file() else [i / 3.0 for i in range(len(paths))]
        # Build exact official prompt, then replace multi_modal_data["image"] with exact perturbed PIL frames
        req = build(engine, paths, engine.build_user_prompt(paths, times))
        rgbs = load_frames_v5(row, canon_mode="none", perturb=args.perturb)
        req["multi_modal_data"]["image"] = [Image.fromarray(im) for im in rgbs]
        return req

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
                print(json.dumps({"event": "skyra_robust_gen", "perturb": args.perturb, "done": len(saved), "total": len(rows)}), flush=True)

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
            print(json.dumps({"event": "skyra_robust_rescore", "perturb": args.perturb, "done": min(len(rows), start + 32), "total": len(rows)}), flush=True)

    print(json.dumps({"event": "skyra_robust_complete", "perturb": args.perturb}), flush=True)


if __name__ == "__main__":
    main()
