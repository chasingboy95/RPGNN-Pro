"""KBS Phase-3 Fast Supplementary Experiments (~5 min total on RTX 2080 Ti).

Addresses the exact empirical gaps raised in the 4-reviewer blind audit:
  1. [adv_ablation_evennet]
       - Adds `ParityGNN (w/o Soft-Purified)` and `EvenNet` (Lei et al., NeurIPS 2022)
         to the exact DICE (20%/40%) & Surrogate Grad-Edge (20%/40%) attack benchmark
         on Roman-Empire and Cora (same seeds & splits as rev2_adversarial_robustness.csv).
  2. [low_label_noisy]
       - Coupled Low-Label (5%, 10%) x Structural Noise (40% Random) stress test on
         Roman-Empire and Cora, comparing MLP, H2GCN-Lite, w/o Soft-Purified,
         ParityGNN (Full), Soft-Parity Only, and Soft-Parity + Raw.
  3. [sim_separation_stats]
       - Measures Warmup MLP edge cosine similarity distributions (clean vs. 40% random
         noise edges: mean, std, max|s - mu|, and separation gap) on Cora, Roman-Empire,
         and Minesweeper to empirically audit Proposition 2 assumptions.

Usage:
  python -u -m experiments.run_kbs_phase3_quick --tasks all
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

from experiments.run_kbs_phase2 import (
    inject_dice_attack,
    inject_surrogate_grad_edge_attack,
)
from experiments.run_kbs_revision import build_weighted_parity_rwr
from src.baselines import MLP, H2GCNLite
from src.config import get_hparams, is_binary_dataset
from src.data import generate_splits, get_dataset, get_splits
from src.engine import set_seed, train_and_eval
from src.graph_ops import build_sym_norm_adj, inject_random_noise_edges
from src.model import ParityGNN
from src.operators import (
    compute_edge_cosine,
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


# ---------------------------------------------------------------------------
# EvenNet (Lei et al., NeurIPS 2022): Even-Order Spectral Polynomial GNN
# ---------------------------------------------------------------------------
class EvenNet(nn.Module):
    """EvenNet (Lei et al., NeurIPS 2022): ignores odd-hop propagation for robustness."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        K: int = 10,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.K = K
        num_even = K // 2 + 1
        # Standard EvenNet GPR-style initialization on even hops: alpha * (1 - alpha)^{2k}
        init_gamma = [alpha * ((1.0 - alpha) ** (2 * k)) for k in range(num_even)]
        self.gamma = nn.Parameter(torch.tensor(init_gamma, dtype=torch.float32))

    def forward(self, x: torch.Tensor, adj_no_loop: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)

        out = self.gamma[0] * h
        curr = h
        for k in range(1, self.K // 2 + 1):
            curr = torch.sparse.mm(adj_no_loop, curr)
            curr = torch.sparse.mm(adj_no_loop, curr)
            out = out + self.gamma[k] * curr
        return out


def _paired_pvals(a: List[float], b: List[float]) -> Tuple[float, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if np.allclose(arr_a, arr_b):
        return 1.0, 1.0
    _, p_t = ttest_rel(arr_a, arr_b)
    try:
        _, p_w = wilcoxon(arr_a, arr_b)
    except ValueError:
        p_w = 1.0
    return float(p_t), float(p_w)


# ---------------------------------------------------------------------------
# Task 1: Table 4 Completion — w/o Soft-Purified + EvenNet under DICE & Grad-Edge
# ---------------------------------------------------------------------------
def run_task_adv_ablation_evennet(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    out_csv = "results/rev3_adv_ablation_evennet.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    settings = [
        ("dice", 0.20),
        ("dice", 0.40),
        ("grad_edge", 0.20),
        ("grad_edge", 0.40),
    ]

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)

        for attack, budget in settings:
            scores = {"w/o Soft-Purified": [], "EvenNet": []}

            ei_dice = None
            if attack == "dice":
                ei_dice = inject_dice_attack(
                    data.edge_index, data.y, data.num_nodes, budget, seed=args.seed
                )

            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                if attack == "dice":
                    ei_adv = ei_dice
                else:
                    ei_adv = inject_surrogate_grad_edge_attack(
                        data.x,
                        data.edge_index,
                        data.y,
                        tr_m,
                        data.num_nodes,
                        budget,
                        seed=args.seed + sid,
                        device=device,
                    )

                adj_no_loop = build_sym_norm_adj(
                    ei_adv, data.num_nodes, add_loops=False, device=device
                )
                odd_raw, even_raw, _ = compute_parity_rwr_topm(
                    ei_adv,
                    data.num_nodes,
                    alpha=hp["alpha"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    device=device,
                )
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

                # ParityGNN (w/o Soft-Purified): [odd_raw, even_raw]
                set_seed(args.seed + sid)
                m_np = ParityGNN(
                    in_dim, hp["hidden"], out_dim, num_ops=2, dropout=hp["dropout"]
                ).to(device)
                sc, _ = train_and_eval(
                    m_np,
                    lambda: m_np(x, [odd_raw, even_raw]),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["w/o Soft-Purified"].append(sc)

                # EvenNet (Lei et al., NeurIPS 2022)
                set_seed(args.seed + sid)
                m_ev = EvenNet(
                    in_dim,
                    hp["hidden"],
                    out_dim,
                    dropout=hp["dropout"],
                    K=10,
                    alpha=hp["alpha"],
                ).to(device)
                sc, _ = train_and_eval(
                    m_ev,
                    lambda: m_ev(x, adj_no_loop),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["EvenNet"].append(sc)

            for mname, vals in scores.items():
                print(
                    f"[adv_add] {ds:12s} | {attack:9s} {int(budget * 100):2d}% | "
                    f"{mname:18s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%"
                )
                rows.append(
                    {
                        "dataset": ds,
                        "attack": attack,
                        "budget_ratio": budget,
                        "model": mname,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "splits": ";".join(f"{v:.4f}" for v in vals),
                    }
                )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 2: Coupled Low-Label (5%, 10%) x 40% Random Noise Stress Test
# ---------------------------------------------------------------------------
def run_task_low_label_noisy(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    ratios = [0.05, 0.10]
    noise_ratio = 0.40
    out_csv = "results/rev3_low_label_noisy.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        x, y = data.x.to(device), data.y.to(device)

        ei_noisy = inject_random_noise_edges(
            data.edge_index, data.num_nodes, noise_ratio=noise_ratio, seed=args.seed
        )
        adj_no_loop = build_sym_norm_adj(
            ei_noisy, data.num_nodes, add_loops=False, device=device
        )
        odd_raw, even_raw, _ = compute_parity_rwr_topm(
            ei_noisy,
            data.num_nodes,
            alpha=hp["alpha"],
            num_iters=10,
            top_m=hp["top_m"],
            zero_diag=True,
            device=device,
        )

        for tr_ratio in ratios:
            splits = generate_splits(
                data.y,
                num_splits=args.num_splits,
                train_ratio=tr_ratio,
                val_ratio=0.20,
                seed=args.seed,
            )
            variants = [
                "MLP",
                "H2GCN-Lite",
                "w/o Soft-Purified",
                "ParityGNN (Full)",
                "Soft-Parity Only",
                "Soft-Parity + Raw",
            ]
            scores = {v: [] for v in variants}

            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
                cos_sim = compute_edge_cosine(ei_noisy.to(device), h_warm)
                soft_w = torch.sigmoid((cos_sim - cos_sim.mean()) / hp["temp"]).clamp(
                    min=1e-4
                )
                pur_op = compute_soft_purified_rwr_topm(
                    ei_noisy,
                    h_warm,
                    data.num_nodes,
                    alpha=hp["alpha"],
                    temp=hp["temp"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    soft_mode="soft",
                    device=device,
                )
                sp_odd, sp_even = build_weighted_parity_rwr(
                    ei_noisy,
                    data.num_nodes,
                    edge_weight=soft_w,
                    alpha=hp["alpha"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    device=device,
                )
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

                # MLP
                set_seed(args.seed + sid)
                m_mlp = MLP(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]).to(
                    device
                )
                sc, _ = train_and_eval(
                    m_mlp,
                    lambda: m_mlp(x),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["MLP"].append(sc)

                # H2GCN-Lite
                set_seed(args.seed + sid)
                m_h2 = H2GCNLite(
                    in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]
                ).to(device)
                sc, _ = train_and_eval(
                    m_h2,
                    lambda: m_h2(x, adj_no_loop),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["H2GCN-Lite"].append(sc)

                for vname, ops in {
                    "w/o Soft-Purified": [odd_raw, even_raw],
                    "ParityGNN (Full)": [odd_raw, even_raw, pur_op],
                    "Soft-Parity Only": [sp_odd, sp_even],
                    "Soft-Parity + Raw": [odd_raw, even_raw, sp_odd, sp_even],
                }.items():
                    set_seed(args.seed + sid)
                    m = ParityGNN(
                        in_dim,
                        hp["hidden"],
                        out_dim,
                        num_ops=len(ops),
                        dropout=hp["dropout"],
                    ).to(device)
                    sc, _ = train_and_eval(
                        m,
                        lambda m=m, ops=ops: m(x, ops),
                        y,
                        tr_d,
                        va_d,
                        te_d,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                        is_binary=is_bin,
                    )
                    scores[vname].append(sc)

            base = scores["w/o Soft-Purified"]
            for vname in variants:
                vals = scores[vname]
                p_t, p_w = (
                    (1.0, 1.0)
                    if vname in ("MLP", "H2GCN-Lite", "w/o Soft-Purified")
                    else _paired_pvals(vals, base)
                )
                print(
                    f"[low_noisy] {ds:12s} | tr={int(tr_ratio * 100):2d}% + 40%N | "
                    f"{vname:18s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}% (p_t={p_t:.3f})"
                )
                rows.append(
                    {
                        "dataset": ds,
                        "train_ratio": tr_ratio,
                        "noise_ratio": noise_ratio,
                        "variant": vname,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "p_ttest_vs_no_pur": round(p_t, 6),
                        "p_wilcoxon_vs_no_pur": round(p_w, 6),
                        "splits": ";".join(f"{v:.4f}" for v in vals),
                    }
                )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 3: Edge Cosine Similarity Separation Audit (Proposition 2 Diagnostics)
# ---------------------------------------------------------------------------
def run_task_sim_separation_stats(args, device: str):
    datasets = args.datasets or ["cora", "roman-empire", "minesweeper"]
    out_csv = "results/rev3_sim_separation_stats.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        data, _, _ = get_dataset(ds)
        splits = get_splits(data, num_splits=3, seed=args.seed)
        ei_clean, _ = remove_self_loops(data.edge_index)
        ei_clean = coalesce(
            to_undirected(ei_clean, num_nodes=data.num_nodes), num_nodes=data.num_nodes
        )
        ei_noisy = inject_random_noise_edges(
            ei_clean, data.num_nodes, noise_ratio=0.40, seed=args.seed
        )

        # Identify which edges in ei_noisy are clean vs. injected noise
        n = data.num_nodes
        clean_codes = set(
            (
                ei_clean[0].numpy().astype(np.int64) * n
                + ei_clean[1].numpy().astype(np.int64)
            ).tolist()
        )
        noisy_codes = ei_noisy[0].numpy().astype(np.int64) * n + ei_noisy[
            1
        ].numpy().astype(np.int64)
        is_clean_mask = torch.tensor(
            [c in clean_codes for c in noisy_codes.tolist()], dtype=torch.bool
        )

        clean_means, noise_means, all_stds, clean_max_dev, mu_shifts = (
            [],
            [],
            [],
            [],
            [],
        )
        for sid, (tr_m, _, _) in enumerate(splits):
            set_seed(args.seed + sid)
            h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
            s_clean_only = compute_edge_cosine(ei_clean.to(device), h_warm).cpu()
            s_noisy_all = compute_edge_cosine(ei_noisy.to(device), h_warm).cpu()

            s_c = s_noisy_all[is_clean_mask]
            s_n = s_noisy_all[~is_clean_mask]
            clean_means.append(float(s_c.mean().item()))
            noise_means.append(float(s_n.mean().item()))
            all_stds.append(float(s_clean_only.std().item()))
            clean_max_dev.append(
                float((s_clean_only - s_clean_only.mean()).abs().max().item())
            )
            mu_shifts.append(float((s_noisy_all.mean() - s_clean_only.mean()).item()))

        row = {
            "dataset": ds,
            "clean_edge_cos_mean": round(float(np.mean(clean_means)), 4),
            "noise_edge_cos_mean": round(float(np.mean(noise_means)), 4),
            "separation_gap": round(
                float(np.mean(clean_means) - np.mean(noise_means)), 4
            ),
            "clean_cos_std": round(float(np.mean(all_stds)), 4),
            "clean_max_abs_dev": round(float(np.mean(clean_max_dev)), 4),
            "delta_mu_40pct_noise": round(float(np.mean(mu_shifts)), 4),
        }
        print(
            f"[sim_stats] {ds:12s} | clean={row['clean_edge_cos_mean']:.4f} | "
            f"noise={row['noise_edge_cos_mean']:.4f} | gap={row['separation_gap']:+.4f} | "
            f"std={row['clean_cos_std']:.4f} | dmu={row['delta_mu_40pct_noise']:+.4f}"
        )
        rows.append(row)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="ParityGNN KBS Phase-3 Fast Supplement"
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        choices=[
            "all",
            "adv_ablation_evennet",
            "low_label_noisy",
            "sim_separation_stats",
        ],
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running KBS Phase-3 fast suite on device={device}, tasks={args.tasks}")

    tasks = (
        ["adv_ablation_evennet", "low_label_noisy", "sim_separation_stats"]
        if "all" in args.tasks
        else args.tasks
    )
    if "adv_ablation_evennet" in tasks:
        run_task_adv_ablation_evennet(args, device)
    if "low_label_noisy" in tasks:
        run_task_low_label_noisy(args, device)
    if "sim_separation_stats" in tasks:
        run_task_sim_separation_stats(args, device)


if __name__ == "__main__":
    main()
