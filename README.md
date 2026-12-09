# ParityGNN

Official PyTorch / PyG implementation of **ParityGNN**: parity-decoupled Random Walk with Restart (RWR) and continuous soft-purified RWR with orthogonal four-channel concatenation and per-channel LayerNorm.

## Directory Structure

```text
.
├── src/                         # Single source of truth for models, operators & utilities
│   ├── config.py                # Dataset groups and unified 3-group hyperparameter protocol
│   ├── data.py                  # Dataset loading & 10-split benchmark generation
│   ├── graph_ops.py             # Symmetric normalized adjacency, noise injection, atomic cache
│   ├── operators.py             # WarmupMLP, Parity RWR (odd/even/all), Soft-Purified RWR
│   ├── model.py                 # ParityGNN architecture
│   ├── baselines.py             # 10 baselines (MLP, GCN, GAT, FAGCN, GPR-GNN, H2GCN-Lite, FSGNN, ACM-GCN, GloGNN, GNNGuard)
│   └── engine.py                # Unified seeding, metric evaluation (Acc / ROC-AUC), training & profiling
│
├── experiments/                 # Paper experiment entrypoints
│   ├── run_main.py              # Main 11-dataset benchmark for ParityGNN
│   ├── run_baselines.py         # Unified runner for all 10 GNN baselines
│   ├── run_ablation.py          # Component ablation study (clean & noisy graphs)
│   ├── run_sensitivity.py       # Hyperparameter sensitivity sweep (alpha, tau, M) + Figure 3
│   ├── run_noise_curve.py       # 5-model noise-edge robustness curves (0%–40%) + Figure 4
│   └── run_efficiency.py        # Parameter count, cold/cached preprocessing, training time & peak GPU memory
│
├── plot_paper_figures.py        # Figure 1 (Pareto efficiency) & Figure 2 (Ablation gains)
├── legacy/                      # Archived v1 discrete-pruning exploration scripts
├── results/                     # Saved CSV/Markdown benchmark tables
└── figures/                     # Generated publication-grade PDF/PNG figures
```

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing Paper Experiments

All scripts can be run directly from the repository root (`python experiments/run_*.py` or `python -m experiments.run_*`).

### 1. Main Benchmark (ParityGNN across 11 datasets)
```bash
python experiments/run_main.py --datasets all
```

### 2. All 10 Baselines (Unified Protocol)
```bash
python experiments/run_baselines.py --datasets all
# Or run specific models / datasets:
python experiments/run_baselines.py --datasets roman-empire cora --models H2GCN-Lite ACM-GCN FSGNN GloGNN GNNGuard
```

### 3. Component Ablation (Clean & 40% Noise)
```bash
python experiments/run_ablation.py --noise_ratio 0.0
python experiments/run_ablation.py --datasets roman-empire amazon-ratings cora --noise_ratio 0.4
```

### 4. Hyperparameter Sensitivity (Figure 3)
```bash
python experiments/run_sensitivity.py
```

### 5. Random Noise-Edge Curves (Figure 4, 5 Models)
```bash
python experiments/run_noise_curve.py --datasets roman-empire cora
```

### 6. Efficiency Benchmark (Time & Peak GPU Memory)
```bash
python experiments/run_efficiency.py --datasets roman-empire,amazon-ratings
```

### 7. Paper Figures (Figure 1 & Figure 2)
```bash
python plot_paper_figures.py
```
