#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs results

echo "=== [1/5] Soft-Parity & Targeted Cross-Class Noise Ablation ==="
python -u -m experiments.run_kbs_revision --tasks soft_parity 2>&1 | tee logs/rev_1_soft_parity.log

echo "=== [2/5] Strong Modern Baselines (APPNP, GCN+Res+LN, GraphSAGE+Res+LN) ==="
python -u -m experiments.run_kbs_revision --tasks baselines 2>&1 | tee logs/rev_2_baselines.log

echo "=== [3/5] Tolokers Dense-Graph Top-M Sensitivity (M=16..256) ==="
python -u -m experiments.run_kbs_revision --tasks dense_topm 2>&1 | tee logs/rev_3_dense_topm.log

echo "=== [4/5] Homophilic T={10,20,30} & Global alpha=0.50 Check ==="
python -u -m experiments.run_kbs_revision --tasks homo_T_alpha 2>&1 | tee logs/rev_4_homo_T_alpha.log

echo "=== [5/5] Unified 11-Dataset ParityGNN Main Stats (Mean ± Std + Per-Split) ==="
python -u -m experiments.run_kbs_revision --tasks main_stats 2>&1 | tee logs/rev_5_main_stats.log

echo "=== ALL KBS REVISION EXPERIMENTS DONE ==="
