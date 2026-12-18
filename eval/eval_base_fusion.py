"""Evaluate Skyra + lambda2 base scores, with Hybrid-OR calibrated only on D-dev."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import eval_metrics as em
from _bootstrap import CODE_ROOT, load_paths


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    dirs = load_paths()["experiment_dirs"]
    v5 = Path(dirs["v5_dir"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-base", type=Path, default=v5 / "cache_lambda2",
                        help="D-dev shard directory, or JSONL with label and s_base")
    parser.add_argument("--skyra", type=Path, default=Path(dirs["v3_e0_dir"]) / "E0/predictions_rescored.jsonl")
    parser.add_argument("--bench-base", type=Path, default=v5 / "final_eval_lambda2_VoVa_Full_fp075/predictions_png.jsonl")
    parser.add_argument("--output", type=Path, default=Path("lambda2_base_hybrid.jsonl"))
    args = parser.parse_args()

    if args.dev_base.is_dir():
        import torch
        dev = []
        for shard in sorted(args.dev_base.glob("dev_shard_*.pt")):
            data = torch.load(shard, map_location="cpu", weights_only=True)
            dev.extend(dict(label=y, s_base=s) for y, s in
                       zip(data["label"].tolist(), data["s_base"].tolist(), strict=True))
    else:
        dev = rows(args.dev_base)
    scores = [[float(r["s_base"]) for r in dev if int(r["label"]) == y] for y in (0, 1)]
    if not all(len(s) and np.isfinite(s).all() for s in scores):
        raise ValueError("Both D-dev classes require finite scores")
    span = (median(scores[1]) - median(scores[0])) / 2
    if span <= 0:
        raise ValueError("D-dev fake median must exceed real median")
    calibration = json.loads((CODE_ROOT / "configs/frozen_decision_v7_dev.json").read_text())["skyra_dev_stats"]
    skyra, base = rows(args.skyra), rows(args.bench_base)
    predictions = []
    for sem, temp in zip(skyra, base, strict=True):
        if sem["video_sha256"] != temp["video_sha256"]:
            raise ValueError("Benchmark score files are misaligned")
        z1 = (float(sem["score"]) - calibration["mid"]) / calibration["span"]
        z2 = float(temp["s_base"]) / span
        score = 0.75 * max(z1, z2) + 0.25 * min(z1, z2)
        if not np.isfinite([z1, z2, score]).all():
            raise ValueError("Non-finite benchmark score")
        record = {k: temp[k] for k in ("video_id", "generator", "label", "video_sha256")}
        predictions.append(json.dumps(dict(record, score=score)))
    if not predictions:
        raise ValueError("Empty benchmark")
    args.output.write_text("\n".join(predictions) + "\n", encoding="utf-8")
    metrics = em.evaluate(em.load(str(args.output), thr=0))["paired_macro"]
    print(json.dumps({"dev_base_span": span, "paired_macro": metrics}, indent=2))


if __name__ == "__main__":
    main()
