"""Score Skyra-RL on D-dev (dev_v4.json, 480 videos from ViF-CoT-4K, 0 overlap with ViF-Bench)
using the exact official Skyra prompt + shared_answer_prefix rescoring from skyra_eval.py.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from textwrap import dedent

V3_DIR = Path("/data/dualdet/new/skyra_tsr_v3_20261126")
SOURCE = Path("/data/dualdet/new/skyra_g0_temporal_20261118_v001")
V4_DIR = Path("/data/dualdet/new/skyra_d3_v4_20261130")
OUT_DIR = Path("/data/dualdet/new/skyra_v7_20261202")
sys.path.insert(0, str(SOURCE))


def main():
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

    rows = json.loads((V4_DIR / "dev_v4.json").read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_path = OUT_DIR / "dev_skyra_rl_gen.jsonl"
    out_path = OUT_DIR / "dev_skyra_rl_rescored.jsonl"

    if out_path.is_file() and len(out_path.read_text().splitlines()) == len(rows):
        print(json.dumps({"event": "dev_skyra_rl_already_done", "n": len(rows)}), flush=True)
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
        return build(engine, paths, engine.build_user_prompt(paths, times))

    # Pass 1: CoT generation (exact same as skyra_eval.py)
    saved = [json.loads(l) for l in gen_path.read_text().splitlines() if l.strip()] if gen_path.is_file() else []
    if len(saved) < len(rows):
        gen_params = SamplingParams(temperature=0, max_tokens=1024, seed=42)
        with gen_path.open("a", encoding="utf-8") as f:
            for start in range(len(saved), len(rows), 16):
                chunk = rows[start : start + 16]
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
                print(json.dumps({"event": "dev_gen_progress", "done": len(saved), "total": len(rows)}), flush=True)

    # Pass 2: Exact shared_answer_prefix rescore (same as skyra_eval.py rescore())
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
            print(json.dumps({"event": "dev_rescore_progress", "done": min(len(rows), start + 32), "total": len(rows)}), flush=True)

    print(json.dumps({"event": "dev_skyra_rl_complete", "n": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
