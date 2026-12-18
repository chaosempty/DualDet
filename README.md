# DualDet: Complementary Semantic Reasoning and Codec-Normalized Temporal Forensics

Official codebase for **DualDet** (ICME 2027, Plan B: zero extra adapter or learned fusion parameters), achieving **95.38% Paired-Macro Accuracy**, **95.19% Fake F1**, **95.58% Real Specificity**, and **98.09% AUROC** across all **2,983 aligned pairs** (3,160 clips, 19 generator-mode subsets) on **ViF-Bench**, and **88.31% Zero-Shot Macro-Averaged Balanced Accuracy** on **GenVideo-Val** (9,302 clips, 10 unseen generators), at fixed threshold `> 0.0`.

---

## 1. Method Overview

DualDet decouples AI-generated video detection into two complementary input regimes and combines their validation-calibrated log-odds through a parameter-free **Hybrid-OR** rule:

1. **Semantic CoT Reasoning Branch (Raw-Pixel Regime — Frozen `Skyra-RL`)**
   - Processes raw 16-frame 256p frames with timestamps via grounded Chain-of-Thought reasoning (`<think>...</think><answer>Fake/Real</answer>`) and extracts continuous `<answer>` log-odds $s_{\text{sem}}$.
   - Standardized on the held-out calibration split $\mathcal{D}_{\text{dev}}$ (480 clips / 240 pairs from ViF-CoT-4K; zero normalized video-ID overlap with CN-TF training or ViF-Bench, aside from three solid-white blank CogVideoX1.5 clips whose exclusion shifts $\mu_{\text{sem}},\sigma_{\text{sem}}$ by `< 0.016` and $\sigma_{\text{temp}}$ by `< 10^{-5}`; upstream training overlap for public `Skyra-RL` cannot be independently verified):
     $$z_1 = \frac{s_{\text{sem}} - \mu_{\text{sem}}}{\sigma_{\text{sem}}}, \quad \mu_{\text{sem}} = -16.703125,\; \sigma_{\text{sem}} = 8.703125.$$

2. **Codec-Normalized Temporal Forensics Branch (`CN-TF`, 0 Extra Classifier/Adapter Params)**
   - Applies deterministic H.264 canonicalization (`dup5_crf23`: `libx264`, `CRF=23`, `preset=fast`, `yuv420p`, single thread; `models/canon_io_v5.py`).
   - Pairs a frozen Anchor ViT $\Phi_o$ with a LoRA-tuned Forensic ViT $\Phi_a$ injected at Decoder Layer 15 (`models/pipeline_v5.py`, `configs/stage2_lora_config.json`), reusing the pretrained language modeling head to output binary forensic log-odds $s_{\text{temp}}$ directly with zero extra classifier heads.
   - Scaled on $\mathcal{D}_{\text{dev}}$ by half its inter-class median gap:
     $$z_2 = \frac{s_{\text{temp}}}{\sigma_{\text{temp}}}, \quad \sigma_{\text{temp}} = 9.875001.$$

3. **Calibrated Asymmetric Evidence Fusion (`CAEF`, Fixed Threshold `> 0.0`)**
   - Parameter-free **Hybrid-OR** rule assigning 75% weight to the larger normalized score and 25% to the smaller one:
     $$s_{\text{hyb}} = 0.5 \max(z_1, z_2) + 0.25 (z_1 + z_2) > 0.$$

---

## 2. Directory Structure

```text
DualDet/
├── README.md                                  # This file
├── reproduce.py                               # Unified reproduction & self-test entry point
├── configs/
│   ├── frozen_decision_v7_dev.json            # Frozen D-dev calibration scalars (Plan B)
│   ├── canon_config_v5.json                   # H.264 yuv420p canonicalizer config (dup5_crf23)
│   ├── stage2_lora_config.json                # CN-TF dual-tower LoRA configuration
│   ├── codec_probe_summary.json               # 305-clip matched codec diagnostic summary (Fig. 1)
│   ├── protocol_audit.json                    # Full split/hash/pair-count & GenVideo audit record
│   └── paths.json                             # Server environment, checkpoint & dataset paths
├── models/
│   ├── canon_io_v5.py                         # Deterministic H.264 canonicalizer & 16-frame loader
│   ├── pipeline_v5.py                         # Dual-tower (Phi_o + Phi_a) CN-TF scorer
│   ├── official_model_engine.py               # Skyra-RL vLLM inference wrapper
│   └── vova_d3_adapter.py                     # Legacy optional adapter (unused in final Plan B)
├── training/
│   ├── dev_calibrate_and_eval_planB.py        # D-dev calibration & ViF-Bench Plan B eval (2,983 pairs)
│   ├── track_b_lambda2_v5.py                  # Stage-2 CN-TF training pipeline
│   └── dev_calibrate_and_eval_v7.py           # Legacy v7 adapter ablation script
└── eval/
    ├── eval_metrics.py                        # Paired-Macro / Pooled / source-grouped Bootstrap CI
    ├── eval_lambda2_3gpu.py                   # Multi-GPU ViF-Bench inference
    ├── eval_genvideo_planB_zeroshot.py        # Zero-shot GenVideo-Val Plan B evaluation (9,302 clips)
    ├── robustness_planB.py                    # Table 3 JPEG / Zoom / Noise robustness (2,983 pairs)
    ├── diag_codec_probe.py                    # 305-clip matched Raw vs H.264 diagnostic probe
    ├── diag_temporal_probe.py                 # Frame-order permutation / reversal diagnostic probe
    └── eval_2x2_and_audit.py                  # Protocol auditor & optional 2x2 branch-input ablation
```

---

## 3. Environment & Reproduction Commands

The Linux paths in `configs/paths.json` and the training and evaluation scripts are examples. Adjust them for your environment before running experiments. Datasets, model weights, and prediction files are not included.

Two Python environments are used on Linux + NVIDIA RTX 3090 (24 GB):
- **CN-TF / Evaluation Environment (`train_py`)**: PyTorch >= 2.1, `transformers`, `peft`, `opencv-python`, `numpy`, `scipy`, `ffmpeg` (`libx264`).
- **Semantic CoT vLLM Environment (`skyra_py`)**: `vllm`, `transformers`, `qwen_vl_utils`, `Pillow`, `opencv-python`.

```bash
# 1. Local offline verification (compiles all 27 .py files + verifies frozen D-dev constants)
python reproduce.py --stage self_test

# 2. Evaluate CN-TF on ViF-Bench (3,160 clips / 2,983 aligned pairs)
python reproduce.py --stage eval_vif

# 3. D-dev calibration & DualDet Plan B evaluation (95.38% Acc / 95.19% F1 / 95.58% Spec / 98.09% AUROC)
python reproduce.py --stage eval_planB

# 4. Table 3 Degradation Robustness (JPEG / Zoom / Noise)
python reproduce.py --stage robustness

# 5. Table 2 Zero-Shot Cross-Dataset Evaluation on GenVideo-Val (9,302 clips)
python reproduce.py --stage genvideo
```
