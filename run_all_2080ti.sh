#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0

echo "=== [1/5] Baselines (All 11 datasets) ==="
python -u -m experiments.run_baselines --datasets all 2>&1 | tee logs/2_baselines.log

echo "=== [2/5] Component Ablation (Clean & 40% Noise) ==="
python -u -m experiments.run_ablation --noise_ratio 0.0 2>&1 | tee logs/3_ablation_clean.log
python -u -m experiments.run_ablation --datasets roman-empire amazon-ratings cora --noise_ratio 0.4 2>&1 | tee logs/3_ablation_noise.log

echo "=== [3/5] Hyperparameter Sensitivity (Figure 5) ==="
python -u -m experiments.run_sensitivity 2>&1 | tee logs/4_sensitivity.log

echo "=== [4/5] 5-Model Noise Curves (Figure 3) ==="
python -u -m experiments.run_noise_curve --datasets roman-empire cora 2>&1 | tee logs/5_noise_curve.log

echo "=== [5/5] Efficiency & Peak GPU Memory (Figure 4, GPU Idle) ==="
python -u -m experiments.run_efficiency --datasets roman-empire,amazon-ratings,tolokers 2>&1 | tee logs/6_efficiency.log

echo "=== ALL DONE ==="
