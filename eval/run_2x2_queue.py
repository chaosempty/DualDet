"""Polite fast-polling GPU watchdog queue for the DualDet 2x2 Input-Regime Ablation.

Mirrors `/data/dualdet/new/icme_rebuttal_ablations/run_queue_when_gpu_free.py`:
  - Polls `nvidia-smi` every 15s; claims a GPU only when `< 1500 MiB` used and `< 5%` util
    across 2 consecutive checks (5s apart), never disturbing other lab jobs.
  - Runs the 4 missing GPU scoring stages (resumable per-clip/per-batch JSONL) and verifies
    exact line counts (480 for D-dev, 3,160 for ViF-Bench).
  - Automatically backs off and retries on transient CUDA OOM.
  - Once all 4 score files are complete, runs CPU offline 2x2 calibration + paired bootstrap CI
    and writes `COMPLETE_2X2_VIF.ok`.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/data/dualdet/new/icme2027_2x2")
SCRIPT = ROOT / "eval_2x2_and_audit.py"
TRAIN_PY = "/data/dualdet/ai/deepvrm_video_v001/env_v001/bin/python"
SKYRA_PY = "/opt/conda/envs/skyra/bin/python"

GPU_STAGES = [
    (
        "dev_cntf_raw",
        [TRAIN_PY, "-u", str(SCRIPT), "--mode", "score_missing", "--branch", "cntf", "--input", "raw", "--split", "dev", "--out-dir", str(ROOT)],
        ROOT / "dev_cntf_raw.jsonl",
        480,
    ),
    (
        "vif_cntf_raw",
        [TRAIN_PY, "-u", str(SCRIPT), "--mode", "score_missing", "--branch", "cntf", "--input", "raw", "--split", "vif", "--out-dir", str(ROOT)],
        ROOT / "vif_cntf_raw.jsonl",
        3160,
    ),
    (
        "dev_skyra_h264",
        [SKYRA_PY, "-u", str(SCRIPT), "--mode", "score_missing", "--branch", "skyra", "--input", "h264", "--split", "dev", "--out-dir", str(ROOT), "--batch-size", "16"],
        ROOT / "dev_skyra_h264.jsonl",
        480,
    ),
    (
        "vif_skyra_h264",
        [SKYRA_PY, "-u", str(SCRIPT), "--mode", "score_missing", "--branch", "skyra", "--input", "h264", "--split", "vif", "--out-dir", str(ROOT), "--batch-size", "16"],
        ROOT / "vif_skyra_h264.jsonl",
        3160,
    ),
]


def count_lines(p: Path) -> int:
    if not p.is_file():
        return 0
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for line in f if line.strip())


def query_free_gpus(max_mem_mib=1500, max_util=5):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    free = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            idx, mem, util = int(parts[0]), int(parts[1]), int(parts[2])
            if mem < max_mem_mib and util < max_util:
                free.append(idx)
    return free


def wait_for_free_gpu():
    last_log = 0.0
    while True:
        f1 = query_free_gpus()
        if f1:
            time.sleep(5)
            f2 = query_free_gpus()
            stable = [g for g in f1 if g in f2]
            if stable:
                return stable[0]
        now = time.monotonic()
        if now - last_log >= 600.0:
            print(json.dumps({"event": "waiting_for_free_gpu", "time": time.strftime("%Y-%m-%d %H:%M:%S")}), flush=True)
            last_log = now
        time.sleep(15)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, cmd, out_jsonl, expected_n in GPU_STAGES:
        while count_lines(out_jsonl) < expected_n:
            gpu = wait_for_free_gpu()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["PYTHONPATH"] = f"/data/dualdet/new/skyra_v5_20261201:/data/dualdet/ai/deepvrm_video_v001:/data/dualdet/new/skyra_g0_temporal_20261118_v001:{ROOT}"
            log_p = ROOT / f"stage_{name}.log"
            prev_size = log_p.stat().st_size if log_p.is_file() else 0
            print(json.dumps({
                "event": "launch_stage",
                "stage": name,
                "gpu": gpu,
                "existing_lines": count_lines(out_jsonl),
                "expected": expected_n,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            }), flush=True)
            with log_p.open("a", encoding="utf-8") as lf:
                ret = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            done_n = count_lines(out_jsonl)
            print(json.dumps({
                "event": "finish_stage",
                "stage": name,
                "gpu": gpu,
                "rc": ret.returncode,
                "lines": done_n,
                "expected": expected_n,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            }), flush=True)
            if ret.returncode == 0 and done_n >= expected_n:
                break
            new_tail = ""
            if log_p.is_file():
                with log_p.open("r", encoding="utf-8", errors="ignore") as lf:
                    lf.seek(prev_size)
                    new_tail = lf.read()[-4000:]
            if "OutOfMemoryError" in new_tail or "CUDA out of memory" in new_tail or "Free memory on device" in new_tail:
                print(json.dumps({"event": "oom_backoff_retry", "stage": name, "gpu": gpu, "time": time.strftime("%Y-%m-%d %H:%M:%S")}), flush=True)
                time.sleep(60)
                continue
            print(json.dumps({"event": "stage_failed_stopping", "stage": name, "rc": ret.returncode}), flush=True)
            sys.exit(ret.returncode)

    # Final CPU-only offline 2x2 evaluation + bootstrap CIs
    eval_log = ROOT / "stage_eval_2x2_vif.log"
    print(json.dumps({"event": "launch_eval_2x2_vif", "time": time.strftime("%Y-%m-%d %H:%M:%S")}), flush=True)
    with eval_log.open("w", encoding="utf-8") as lf:
        ret = subprocess.run(
            [TRAIN_PY, "-u", str(SCRIPT), "--mode", "eval_2x2", "--split", "vif", "--out-dir", str(ROOT)],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    if ret.returncode != 0:
        print(json.dumps({"event": "eval_2x2_failed", "rc": ret.returncode}), flush=True)
        sys.exit(ret.returncode)

    (ROOT / "COMPLETE_2X2_VIF.ok").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"), encoding="utf-8")
    print(json.dumps({"event": "all_2x2_vif_stages_complete", "time": time.strftime("%Y-%m-%d %H:%M:%S")}), flush=True)


if __name__ == "__main__":
    main()
