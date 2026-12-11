#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs results

echo "=== [1/5] APPNP Edge-Dropout Fix (All 11) + Classic 4 for Res+LN Baselines ==="
python -u -m experiments.run_kbs_phase2 --tasks appnp_and_classic 2>&1 | tee logs/rev2_1_appnp_classic.log

echo "=== [2/5] Modern Spectral & Heterophilic Baselines (BernNet, JacobiConv, OrderedGNN) ==="
python -u -m experiments.run_kbs_phase2 --tasks modern_sota 2>&1 | tee logs/rev2_2_modern_sota.log

echo "=== [3/5] Structured Adversarial Robustness (DICE & Surrogate Grad-Edge) ==="
python -u -m experiments.run_kbs_phase2 --tasks adversarial_robustness 2>&1 | tee logs/rev2_3_adversarial.log

echo "=== [4/5] Low-Label Warmup Stress Test (5%, 10%, 20%, 48% Train Ratios) ==="
python -u -m experiments.run_kbs_phase2 --tasks low_label_stress 2>&1 | tee logs/rev2_4_low_label.log

echo "=== [5/5] Modern Baselines Efficiency Profile (Roman-Empire, Amazon-Ratings, Tolokers) ==="
python -u -m experiments.run_kbs_phase2 --tasks efficiency_modern 2>&1 | tee logs/rev2_5_efficiency.log

echo "=== ALL KBS PHASE-2 EXPERIMENTS DONE ==="
