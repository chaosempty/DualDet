"""Unified reproducibility entry point for DualDet (ICME submission, Plan B: 0 extra params).

Usage:
  python reproduce.py --stage self_test     # Local offline check: py_compile + imports + frozen D-dev constants
  python reproduce.py --stage eval_vif      # Evaluate codec-normalized temporal backbone (lambda2_Base) on ViF-Bench
  python reproduce.py --stage eval_planB    # D-dev calibration + DualDet Hybrid-OR (95.38% Acc / 95.19% F1 / 95.57% Spec)
  python reproduce.py --stage robustness    # Table 3 JPEG / Zoom / Noise robustness for Plan B on ViF-Bench
  python reproduce.py --stage ablation_vova # Optional Table 2 ablation: +VoVa-D3 Adapter (+976K params, 95.16% Acc)
  python reproduce.py --stage genvideo      # Cross-dataset GenVideo-Val (DeMamba) evaluation
"""
import argparse
import json
import py_compile
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import CODE_ROOT, load_paths


def run_self_test():
    print("[1/3] Compiling all Python files in ICME/code ...")
    py_files = sorted(CODE_ROOT.rglob("*.py"))
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"  OK: {len(py_files)} Python files passed py_compile.")

    print("[2/3] Verifying frozen D-dev calibration & paths config ...")
    frozen = json.loads((CODE_ROOT / "configs/frozen_decision_v7_dev.json").read_text(encoding="utf-8"))
    assert abs(frozen["skyra_dev_stats"]["mid"] - (-16.703125)) < 1e-4
    assert abs(frozen["skyra_dev_stats"]["span"] - 8.703125) < 1e-4
    assert abs(frozen["models"]["lambda2_base"]["v5_dev_span"] - 9.875001) < 1e-4
    assert frozen["models"]["lambda2_base"]["extra_adapter_params"] == 0
    paths = load_paths()
    print(f"  OK: frozen D-dev constants (Plan B sp_base=9.875001) & paths.json verified ({len(paths)} sections).")

    print("[3/3] Verifying local module imports ...")
    import eval_metrics  # noqa: F401
    print("  OK: eval_metrics imported.")
    try:
        import canon_io_v5  # noqa: F401
        import genvideo_io  # noqa: F401
        print("  OK: canon_io_v5 & genvideo_io imported.")
    except ImportError as e:
        print(f"  SKIP (optional on non-GPU host): {e}")
    print("ALL SELF-TESTS PASSED! ICME/code (Plan B) is self-contained and ready to run.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["self_test", "eval_vif", "eval_planB", "robustness", "ablation_vova", "genvideo"],
        default="self_test",
    )
    args = ap.parse_args()

    if args.stage == "self_test":
        run_self_test()
        return

    paths = load_paths()
    train_py = paths["python_envs"]["train_py"]
    py_exe = train_py if Path(train_py).is_file() else sys.executable

    stage_to_script = {
        "eval_vif": CODE_ROOT / "eval/eval_lambda2_3gpu.py",
        "eval_planB": CODE_ROOT / "training/dev_calibrate_and_eval_planB.py",
        "robustness": CODE_ROOT / "eval/robustness_planB.py",
        "ablation_vova": CODE_ROOT / "training/dev_calibrate_and_eval_v7.py",
        "genvideo": CODE_ROOT / "eval/eval_genvideo_planB_zeroshot.py",
    }
    script = stage_to_script[args.stage]
    print(f"Launching stage={args.stage}: {py_exe} -Bu {script}")
    subprocess.run([py_exe, "-Bu", str(script)], cwd=str(CODE_ROOT), check=True)


if __name__ == "__main__":
    main()
