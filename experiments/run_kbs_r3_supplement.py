"""KBS R3 Targeted Supplementary Experiments (~12-18 min total on RTX 2080 Ti).

Directly addresses every empirical concern raised by Reviewer 3 (Graph Robustness)
plus overlapping R2/R4 requests, using the exact splits, seeds, and hyperparameters
of the RPGNN-Pro codebase:

  1. [backbone_pruning] -> results/r3_supp_backbone_pruning.csv
     - Backbone-matched discrete edge pruning controls on the exact ParityGNN backbone:
       * `ParityGNN + Hard-Jaccard`: raw-feature Jaccard (binary) / Cosine (continuous)
         hard edge pruning + ParityGNN parity operators [odd, even].
       * `ParityGNN + Hard-Warmup`: hard-thresholding WarmupMLP cosine similarity at
         s_uv >= mu + ParityGNN parity operators [odd, even] (isolates soft vs. hard
         purification on the exact same signal & backbone).
     - Evaluated on Roman-Empire and Cora under DICE (20%, 40%) & Margin-Hub (20%, 40%).

  2. [pgd_and_feat_attack] -> results/r3_supp_pgd_topo_attack.csv & results/r3_supp_feat_noise.csv
     - Part 2a: True gradient-based topology poisoning attack (PR-BCD / PGD-Topo)
       computing exact adjacency gradients w.r.t. a 2-layer GCN surrogate over
       randomized candidate edge blocks (budget 5%, 10% of |E|) on Cora & Roman-Empire.
     - Part 2b: Feature perturbation stress test (Gaussian feature noise sigma in {0.1, 0.3, 0.5}
       and random feature masking p in {0.2, 0.4}) directly attacking Stage 1 WarmupMLP.

  3. [variants_clean] -> results/r3_supp_variants_clean.csv
     - Clean-graph 10-split accuracy + efficiency (params, train time, peak VRAM) of
       `Soft-Parity Only`, `Soft-Parity + Raw`, and `EvenNet` across all 11 benchmarks
       to complete Table 1 and Table 5 symmetrically.

  4. [sim_diagnostics] -> results/r3_supp_sim_diagnostics.csv
     - Full distributional diagnostics (mean, std, quantiles q10/q50/q90, gap, delta_mu,
       AUROC, overlap rate) of WarmupMLP edge similarity s_uv across all 4 datasets
       (Cora, Roman-Empire, Amazon-Ratings, Minesweeper) under 40% Random Noise,
       DICE 40%, Margin-Hub 40%, and PR-BCD 10%.

  5. [h2gcn_clean_lowlabel] -> results/r3_supp_h2gcn_clean_lowlabel.csv
     - Clean-graph H2GCN-Lite low-label rows (5%, 10%, 20%, 48%) on Cora & Roman-Empire
       to fill the blank cells in the top half of Table 7.

Usage (from RPGNN-Pro repo root):
  cp run_kbs_r3_supplement.py experiments/run_kbs_r3_supplement.py
  python -u -m experiments.run_kbs_r3_supplement --tasks all
  # Or run specific tasks:
  python -u -m experiments.run_kbs_r3_supplement --tasks backbone_pruning pgd_and_feat_attack
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.utils import coalesce, degree, remove_self_loops, to_undirected

from experiments.run_kbs_phase2 import (
    inject_dice_attack,
    inject_surrogate_grad_edge_attack,
)
from experiments.run_kbs_phase3_quick import EvenNet
from experiments.run_kbs_revision import build_weighted_parity_rwr
from src.baselines import GCN, GNNGuard, H2GCNLite
from src.config import ALL_DATASETS, get_hparams, is_binary_dataset
from src.data import generate_splits, get_dataset, get_splits
from src.engine import (
    count_params,
    get_peak_mem_mb,
    reset_mem_stats,
    set_seed,
    sync_device,
    train_and_eval,
)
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
# Helpers: Discrete Edge Pruning & True Gradient-Based PR-BCD Topology Attack
# ---------------------------------------------------------------------------
def _undirected_unique_pairs(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    ei, _ = remove_self_loops(edge_index.detach().cpu())
    ei = coalesce(to_undirected(ei, num_nodes=num_nodes), num_nodes=num_nodes)
    mask = ei[0] < ei[1]
    return ei[:, mask]


def prune_edges_hard_jaccard_or_cosine(
    edge_index: torch.Tensor,
    x: torch.Tensor,
    num_nodes: int,
    threshold: float = 0.01,
) -> torch.Tensor:
    """Discrete raw-feature pruning matching GCN-Jaccard (Jaccard for non-neg/binary, Cosine otherwise)."""
    pairs = _undirected_unique_pairs(edge_index, num_nodes)
    if pairs.size(1) == 0:
        return edge_index
    u, v = pairs[0], pairs[1]
    x_cpu = x.detach().cpu()

    is_binary_like = bool((x_cpu >= 0).all() and ((x_cpu == 0) | (x_cpu == 1)).all())
    if is_binary_like:
        xu, xv = x_cpu[u] > 0, x_cpu[v] > 0
        inter = (xu & xv).sum(dim=-1).float()
        union = (xu | xv).sum(dim=-1).float().clamp(min=1.0)
        sim = inter / union
        keep = sim > threshold
    else:
        x_norm = F.normalize(x_cpu, p=2, dim=-1, eps=1e-8)
        sim = (x_norm[u] * x_norm[v]).sum(dim=-1)
        # Drop edges below global mean similarity (matches centered threshold without leakage)
        keep = sim >= sim.mean()

    if keep.sum().item() == 0:
        keep = torch.ones_like(keep, dtype=torch.bool)
    kept = pairs[:, keep]
    out = torch.cat([kept, kept.flip(0)], dim=1)
    return coalesce(out, num_nodes=num_nodes)


def prune_edges_hard_warmup(
    edge_index: torch.Tensor,
    h_warm: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Exact discrete hard-threshold ablation of our centered WarmupMLP similarity (keep s_uv >= mu)."""
    pairs = _undirected_unique_pairs(edge_index, num_nodes)
    if pairs.size(1) == 0:
        return edge_index
    h_cpu = h_warm.detach().cpu()
    sim = compute_edge_cosine(pairs, h_cpu)
    keep = sim >= sim.mean()
    if keep.sum().item() == 0:
        keep = torch.ones_like(keep, dtype=torch.bool)
    kept = pairs[:, keep]
    out = torch.cat([kept, kept.flip(0)], dim=1)
    return coalesce(out, num_nodes=num_nodes)


class _WeightedSurrogateGCN(nn.Module):
    """2-layer GCN supporting differentiable edge weights for PR-BCD / PGD topology gradients."""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def _spmm_weighted(
        self,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        x: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        row, col = edge_index[0], edge_index[1]
        deg = torch.zeros(num_nodes, device=x.device, dtype=edge_weight.dtype)
        deg.index_add_(0, row, edge_weight)
        deg_inv_sqrt = deg.clamp(min=1e-6).pow(-0.5)
        norm_w = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        msg = x[col] * norm_w.unsqueeze(-1)
        out = torch.zeros_like(x)
        out.index_add_(0, row, msg)
        return out

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        h = self.lin1(x)
        h = self._spmm_weighted(edge_index, edge_weight, h, num_nodes)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        h = self._spmm_weighted(edge_index, edge_weight, h, num_nodes)
        return h


def _project_l1_box(v: torch.Tensor, budget: float, iters: int = 30) -> torch.Tensor:
    """Project v onto {0 <= w <= 1, sum(w) <= budget} via bisection."""
    clamped = v.clamp(0.0, 1.0)
    if clamped.sum().item() <= budget:
        return clamped
    lo = float((v - 1.0).min().item())
    hi = float(v.max().item())
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (v - mid).clamp(0.0, 1.0).sum().item() > budget:
            lo = mid
        else:
            hi = mid
    return (v - hi).clamp(0.0, 1.0)


def inject_prbcd_pgd_topology_attack(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    num_nodes: int,
    budget_ratio: float,
    seed: int = 42,
    device: str = "cuda",
    block_size: int = 40000,
    pgd_steps: int = 20,
    lr_pgd: float = 0.2,
) -> torch.Tensor:
    """True gradient-based PR-BCD / PGD topology poisoning attack (Geisler et al., NeurIPS 2021).

    1. Trains a clean 2-layer GCN surrogate on `train_mask` and generates pseudo-labels
       for unlabeled nodes (standard untargeted poisoning setup without test-label leakage).
    2. Samples a randomized block of candidate undirected edge perturbations (existing edges
       for deletion + non-existing edges for insertion) and performs projected gradient ascent
       using exact gradients dL/de of the surrogate cross-entropy loss w.r.t. edge weights.
    3. Projects onto the discrete L0 budget round(budget_ratio * |E_undir|) by selecting the
       highest-mass perturbed edges.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)

    pairs = _undirected_unique_pairs(edge_index, num_nodes)
    num_undir = pairs.size(1)
    budget = max(1, int(round(budget_ratio * num_undir)))

    u_ex = pairs[0].numpy().astype(np.int64)
    v_ex = pairs[1].numpy().astype(np.int64)
    exist_codes = set((u_ex * num_nodes + v_ex).tolist())

    # 1. Train clean GCN surrogate
    x_d = x.to(device)
    y_d = y.to(device)
    tr_d = train_mask.to(device)
    num_classes = int(y.max().item()) + 1

    self_loops = torch.arange(num_nodes, device=device)
    sl_ei = torch.stack([self_loops, self_loops], dim=0)
    clean_ei = torch.cat([pairs.to(device), pairs.flip(0).to(device), sl_ei], dim=1)
    clean_w = torch.ones(clean_ei.size(1), device=device)

    surr = _WeightedSurrogateGCN(x.size(1), 64, num_classes, dropout=0.5).to(device)
    opt = torch.optim.Adam(surr.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(150):
        surr.train()
        opt.zero_grad(set_to_none=True)
        logits = surr(x_d, clean_ei, clean_w, num_nodes)
        loss = F.cross_entropy(logits[tr_d], y_d[tr_d])
        loss.backward()
        opt.step()

    surr.eval()
    for p in surr.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        pseudo_y = surr(x_d, clean_ei, clean_w, num_nodes).argmax(dim=-1)
    target_y = torch.where(tr_d, y_d, pseudo_y)

    # 2. Construct randomized candidate perturbation block (existing + non-existing edges)
    # Include up to block_size // 2 existing edges and block_size // 2 non-existing edges
    n_ex_cand = min(num_undir, block_size // 2)
    ex_idx = (
        rng.choice(num_undir, size=n_ex_cand, replace=False)
        if n_ex_cand < num_undir
        else np.arange(num_undir)
    )
    ex_cand_u = u_ex[ex_idx]
    ex_cand_v = v_ex[ex_idx]
    ex_cand_mask = np.zeros(num_undir, dtype=bool)
    ex_cand_mask[ex_idx] = True
    fixed_u = u_ex[~ex_cand_mask]
    fixed_v = v_ex[~ex_cand_mask]

    n_add_cand = max(budget * 4, block_size - n_ex_cand)
    add_u_list, add_v_list = [], []
    added_codes = set()
    batch = max(n_add_cand * 2, 4096)
    while len(add_u_list) < n_add_cand:
        cu = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        cv = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        ok = cu != cv
        cu, cv = cu[ok], cv[ok]
        lo = np.minimum(cu, cv)
        hi = np.maximum(cu, cv)
        codes = lo * num_nodes + hi
        for a, b, c in zip(lo.tolist(), hi.tolist(), codes.tolist()):
            if c not in exist_codes and c not in added_codes:
                added_codes.add(c)
                add_u_list.append(a)
                add_v_list.append(b)
                if len(add_u_list) == n_add_cand:
                    break

    cand_u = np.concatenate([ex_cand_u, np.array(add_u_list, dtype=np.int64)])
    cand_v = np.concatenate([ex_cand_v, np.array(add_v_list, dtype=np.int64)])
    base_state = np.concatenate(
        [
            np.ones(n_ex_cand, dtype=np.float32),
            np.zeros(n_add_cand, dtype=np.float32),
        ]
    )

    cand_u_t = torch.tensor(cand_u, dtype=torch.long, device=device)
    cand_v_t = torch.tensor(cand_v, dtype=torch.long, device=device)
    base_t = torch.tensor(base_state, dtype=torch.float32, device=device)
    cand_ei = torch.cat(
        [
            torch.stack([cand_u_t, cand_v_t], dim=0),
            torch.stack([cand_v_t, cand_u_t], dim=0),
        ],
        dim=1,
    )

    if len(fixed_u) > 0:
        fu_t = torch.tensor(fixed_u, dtype=torch.long, device=device)
        fv_t = torch.tensor(fixed_v, dtype=torch.long, device=device)
        fixed_ei = torch.cat(
            [torch.stack([fu_t, fv_t], dim=0), torch.stack([fv_t, fu_t], dim=0), sl_ei],
            dim=1,
        )
    else:
        fixed_ei = sl_ei
    fixed_w = torch.ones(fixed_ei.size(1), device=device)
    full_ei = torch.cat([fixed_ei, cand_ei], dim=1)

    # 3. Projected Gradient Ascent on continuous flip variable p in [0, 1]
    p_flip = torch.zeros(len(cand_u), device=device, requires_grad=True)
    for step in range(pgd_steps):
        if p_flip.grad is not None:
            p_flip.grad.zero_()
        # Effective edge weight: if base=1, weight = 1 - p_flip; if base=0, weight = p_flip
        eff_w = base_t * (1.0 - p_flip) + (1.0 - base_t) * p_flip
        full_w = torch.cat([fixed_w, eff_w, eff_w], dim=0)
        logits = surr(x_d, full_ei, full_w, num_nodes)
        # Maximize cross-entropy loss on unlabeled nodes (or all nodes for untargeted poisoning)
        loss = F.cross_entropy(logits[~tr_d], target_y[~tr_d])
        grad = torch.autograd.grad(loss, p_flip)[0]
        with torch.no_grad():
            step_size = lr_pgd / np.sqrt(step + 1.0)
            p_next = _project_l1_box(p_flip + step_size * grad, float(budget))
            p_flip.copy_(p_next)

    # 4. Discretize top-budget flips
    with torch.no_grad():
        top_idx = (
            torch.topk(p_flip, k=min(budget, p_flip.numel())).indices.cpu().numpy()
        )
    final_state = base_state.copy()
    final_state[top_idx] = 1.0 - final_state[top_idx]

    kept_mask = final_state > 0.5
    final_u = np.concatenate([fixed_u, cand_u[kept_mask]])
    final_v = np.concatenate([fixed_v, cand_v[kept_mask]])
    if len(final_u) == 0:
        return edge_index
    fu = torch.tensor(final_u, dtype=torch.long)
    fv = torch.tensor(final_v, dtype=torch.long)
    adv_ei = torch.cat(
        [torch.stack([fu, fv], dim=0), torch.stack([fv, fu], dim=0)], dim=1
    )
    return coalesce(adv_ei, num_nodes=num_nodes)


def corrupt_node_features(
    x: torch.Tensor,
    mode: str,
    level: float,
    seed: int = 42,
) -> torch.Tensor:
    """Apply Gaussian feature noise (scaled by feature std) or random feature masking."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_cpu = x.detach().cpu().float()
    if mode == "gaussian":
        feat_std = x_cpu.std(dim=0, keepdim=True).clamp(min=1e-4)
        noise = torch.randn(x_cpu.shape, generator=g) * (level * feat_std)
        return x_cpu + noise
    if mode == "mask":
        keep = (torch.rand(x_cpu.shape, generator=g) >= level).float()
        return x_cpu * keep
    raise ValueError(f"Unsupported feature corruption mode: {mode}")


# ---------------------------------------------------------------------------
# Task 1: Backbone-Matched Discrete Pruning Control (R3 Major #3)
# ---------------------------------------------------------------------------
def run_task_backbone_pruning(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    out_csv = "results/r3_supp_backbone_pruning.csv"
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
            scores = {
                "ParityGNN + Hard-Jaccard": [],
                "ParityGNN + Hard-Warmup": [],
            }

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

                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

                # (a) ParityGNN + Hard-Jaccard / Cosine (raw-feature discrete pruning)
                ei_jacc = prune_edges_hard_jaccard_or_cosine(
                    ei_adv, data.x, data.num_nodes, threshold=0.01
                )
                odd_j, even_j, _ = compute_parity_rwr_topm(
                    ei_jacc,
                    data.num_nodes,
                    alpha=hp["alpha"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    device=device,
                )
                set_seed(args.seed + sid)
                m_j = ParityGNN(
                    in_dim, hp["hidden"], out_dim, num_ops=2, dropout=hp["dropout"]
                ).to(device)
                sc_j, _ = train_and_eval(
                    m_j,
                    lambda: m_j(x, [odd_j, even_j]),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["ParityGNN + Hard-Jaccard"].append(sc_j)

                # (b) ParityGNN + Hard-Warmup (hard-pruning WarmupMLP s_uv < mu)
                set_seed(args.seed + sid)
                h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
                ei_hw = prune_edges_hard_warmup(ei_adv, h_warm, data.num_nodes)
                odd_hw, even_hw, _ = compute_parity_rwr_topm(
                    ei_hw,
                    data.num_nodes,
                    alpha=hp["alpha"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    device=device,
                )
                set_seed(args.seed + sid)
                m_hw = ParityGNN(
                    in_dim, hp["hidden"], out_dim, num_ops=2, dropout=hp["dropout"]
                ).to(device)
                sc_hw, _ = train_and_eval(
                    m_hw,
                    lambda: m_hw(x, [odd_hw, even_hw]),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["ParityGNN + Hard-Warmup"].append(sc_hw)

            for mname, vals in scores.items():
                print(
                    f"[backbone_prune] {ds:12s} | {attack:9s} {int(budget * 100):2d}% | "
                    f"{mname:25s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%"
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
# Task 2: True Gradient-Based PR-BCD Topology Attack + Feature Perturbation (R3 Major #2)
# ---------------------------------------------------------------------------
def _eval_robust_suite(
    ds: str,
    x_eval: torch.Tensor,
    ei_eval: torch.Tensor,
    y: torch.Tensor,
    tr_m: torch.Tensor,
    va_m: torch.Tensor,
    te_m: torch.Tensor,
    in_dim: int,
    out_dim: int,
    hp: dict,
    is_bin: bool,
    seed: int,
    epochs: int,
    device: str,
    include_gnnguard: bool = True,
) -> Dict[str, float]:
    """Evaluate ParityGNN variants + baselines on a given (x_eval, ei_eval, split)."""
    num_nodes = x_eval.size(0)
    x_d, y_d = x_eval.to(device), y.to(device)
    tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

    adj_no_loop = build_sym_norm_adj(ei_eval, num_nodes, add_loops=False, device=device)
    odd_raw, even_raw, _ = compute_parity_rwr_topm(
        ei_eval,
        num_nodes,
        alpha=hp["alpha"],
        num_iters=10,
        top_m=hp["top_m"],
        zero_diag=True,
        device=device,
    )

    set_seed(seed)
    h_warm = get_warmup_features(x_eval, y, tr_m, device=device)
    cos_sim = compute_edge_cosine(ei_eval.to(device), h_warm)
    soft_w = torch.sigmoid((cos_sim - cos_sim.mean()) / hp["temp"]).clamp(min=1e-4)
    pur_op = compute_soft_purified_rwr_topm(
        ei_eval,
        h_warm,
        num_nodes,
        alpha=hp["alpha"],
        temp=hp["temp"],
        num_iters=10,
        top_m=hp["top_m"],
        zero_diag=True,
        soft_mode="soft",
        device=device,
    )
    sp_odd, sp_even = build_weighted_parity_rwr(
        ei_eval,
        num_nodes,
        edge_weight=soft_w,
        alpha=hp["alpha"],
        num_iters=10,
        top_m=hp["top_m"],
        zero_diag=True,
        device=device,
    )

    res = {}
    variant_ops = {
        "w/o Soft-Purified": [odd_raw, even_raw],
        "ParityGNN (Full)": [odd_raw, even_raw, pur_op],
        "Soft-Parity Only": [sp_odd, sp_even],
        "Soft-Parity + Raw": [odd_raw, even_raw, sp_odd, sp_even],
    }
    for vname, ops in variant_ops.items():
        set_seed(seed)
        m = ParityGNN(
            in_dim, hp["hidden"], out_dim, num_ops=len(ops), dropout=hp["dropout"]
        ).to(device)
        sc, _ = train_and_eval(
            m,
            lambda m=m, ops=ops: m(x_d, ops),
            y_d,
            tr_d,
            va_d,
            te_d,
            lr=hp["lr"],
            wd=hp["wd"],
            epochs=epochs,
            is_binary=is_bin,
        )
        res[vname] = sc

    # H2GCN-Lite
    set_seed(seed)
    m_h2 = H2GCNLite(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]).to(device)
    sc, _ = train_and_eval(
        m_h2,
        lambda: m_h2(x_d, adj_no_loop),
        y_d,
        tr_d,
        va_d,
        te_d,
        lr=hp["lr"],
        wd=hp["wd"],
        epochs=epochs,
        is_binary=is_bin,
    )
    res["H2GCN-Lite"] = sc

    # EvenNet
    set_seed(seed)
    m_ev = EvenNet(
        in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], K=10, alpha=hp["alpha"]
    ).to(device)
    sc, _ = train_and_eval(
        m_ev,
        lambda: m_ev(x_d, adj_no_loop),
        y_d,
        tr_d,
        va_d,
        te_d,
        lr=hp["lr"],
        wd=hp["wd"],
        epochs=epochs,
        is_binary=is_bin,
    )
    res["EvenNet"] = sc

    if include_gnnguard:
        set_seed(seed)
        ei_d = ei_eval.to(device)
        m_gg = GNNGuard(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]).to(device)
        sc, _ = train_and_eval(
            m_gg,
            lambda: m_gg(x_d, ei_d),
            y_d,
            tr_d,
            va_d,
            te_d,
            lr=hp["lr"],
            wd=hp["wd"],
            epochs=epochs,
            is_binary=is_bin,
        )
        res["GNNGuard"] = sc

    return res


def run_task_pgd_and_feat_attack(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    os.makedirs("results", exist_ok=True)

    # Part 2a: PR-BCD / PGD Topology Poisoning Attack
    pgd_csv = "results/r3_supp_pgd_topo_attack.csv"
    pgd_rows = []
    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)

        for budget in [0.05, 0.10]:
            agg: Dict[str, List[float]] = {}
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                ei_adv = inject_prbcd_pgd_topology_attack(
                    data.x,
                    data.edge_index,
                    data.y,
                    tr_m,
                    data.num_nodes,
                    budget_ratio=budget,
                    seed=args.seed + sid,
                    device=device,
                )
                res = _eval_robust_suite(
                    ds,
                    data.x,
                    ei_adv,
                    data.y,
                    tr_m,
                    va_m,
                    te_m,
                    in_dim,
                    out_dim,
                    hp,
                    is_bin,
                    seed=args.seed + sid,
                    epochs=args.epochs,
                    device=device,
                    include_gnnguard=True,
                )
                for k, v in res.items():
                    agg.setdefault(k, []).append(v)

            for mname, vals in agg.items():
                print(
                    f"[prbcd_pgd] {ds:12s} | budget={int(budget * 100):2d}% | "
                    f"{mname:18s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%"
                )
                pgd_rows.append(
                    {
                        "dataset": ds,
                        "attack": "prbcd_pgd",
                        "budget_ratio": budget,
                        "model": mname,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "splits": ";".join(f"{v:.4f}" for v in vals),
                    }
                )

    with open(pgd_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pgd_rows[0].keys()))
        w.writeheader()
        w.writerows(pgd_rows)
    print(f"Saved {pgd_csv}")

    # Part 2b: Feature Perturbation Stress Test (attacks Stage 1 WarmupMLP directly)
    feat_csv = "results/r3_supp_feat_noise.csv"
    feat_rows = []
    feat_settings = [
        ("gaussian", 0.10),
        ("gaussian", 0.30),
        ("gaussian", 0.50),
        ("mask", 0.20),
        ("mask", 0.40),
    ]
    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)

        for mode, level in feat_settings:
            agg = {}
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                x_corrupt = corrupt_node_features(
                    data.x, mode=mode, level=level, seed=args.seed + sid
                )
                res = _eval_robust_suite(
                    ds,
                    x_corrupt,
                    data.edge_index,
                    data.y,
                    tr_m,
                    va_m,
                    te_m,
                    in_dim,
                    out_dim,
                    hp,
                    is_bin,
                    seed=args.seed + sid,
                    epochs=args.epochs,
                    device=device,
                    include_gnnguard=False,
                )
                for k, v in res.items():
                    agg.setdefault(k, []).append(v)

            for mname, vals in agg.items():
                print(
                    f"[feat_noise] {ds:12s} | {mode:8s} {level:.2f} | "
                    f"{mname:18s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%"
                )
                feat_rows.append(
                    {
                        "dataset": ds,
                        "corruption": mode,
                        "level": level,
                        "model": mname,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "splits": ";".join(f"{v:.4f}" for v in vals),
                    }
                )

    with open(feat_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(feat_rows[0].keys()))
        w.writeheader()
        w.writerows(feat_rows)
    print(f"Saved {feat_csv}")


# ---------------------------------------------------------------------------
# Task 3: Clean-Graph 11-Benchmark Accuracy & Efficiency of Variants + EvenNet
# ---------------------------------------------------------------------------
def run_task_variants_clean(args, device: str):
    datasets = args.datasets or list(ALL_DATASETS)
    out_csv = "results/r3_supp_variants_clean.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)

        adj_no_loop = build_sym_norm_adj(
            data.edge_index, data.num_nodes, add_loops=False, device=device
        )
        odd_raw, even_raw, _ = compute_parity_rwr_topm(
            data.edge_index,
            data.num_nodes,
            alpha=hp["alpha"],
            num_iters=10,
            top_m=hp["top_m"],
            zero_diag=True,
            device=device,
        )

        scores = {"Soft-Parity Only": [], "Soft-Parity + Raw": [], "EvenNet": []}
        times = {k: [] for k in scores}
        mems = {k: [] for k in scores}
        params = {}

        for sid, (tr_m, va_m, te_m) in enumerate(splits):
            tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

            set_seed(args.seed + sid)
            h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
            cos_sim = compute_edge_cosine(data.edge_index.to(device), h_warm)
            soft_w = torch.sigmoid((cos_sim - cos_sim.mean()) / hp["temp"]).clamp(
                min=1e-4
            )
            sp_odd, sp_even = build_weighted_parity_rwr(
                data.edge_index,
                data.num_nodes,
                edge_weight=soft_w,
                alpha=hp["alpha"],
                num_iters=10,
                top_m=hp["top_m"],
                zero_diag=True,
                device=device,
            )

            for vname, ops in [
                ("Soft-Parity Only", [sp_odd, sp_even]),
                ("Soft-Parity + Raw", [odd_raw, even_raw, sp_odd, sp_even]),
            ]:
                set_seed(args.seed + sid)
                reset_mem_stats(device)
                m = ParityGNN(
                    in_dim,
                    hp["hidden"],
                    out_dim,
                    num_ops=len(ops),
                    dropout=hp["dropout"],
                ).to(device)
                params[vname] = count_params(m)
                sc, dt = train_and_eval(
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
                times[vname].append(dt)
                mems[vname].append(get_peak_mem_mb(device))

            set_seed(args.seed + sid)
            reset_mem_stats(device)
            m_ev = EvenNet(
                in_dim,
                hp["hidden"],
                out_dim,
                dropout=hp["dropout"],
                K=10,
                alpha=hp["alpha"],
            ).to(device)
            params["EvenNet"] = count_params(m_ev)
            sc, dt = train_and_eval(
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
            times["EvenNet"].append(dt)
            mems["EvenNet"].append(get_peak_mem_mb(device))

        for mname in ["Soft-Parity Only", "Soft-Parity + Raw", "EvenNet"]:
            vals = scores[mname]
            print(
                f"[clean_11] {ds:14s} | {mname:18s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}% "
                f"| params={params[mname]} | {np.mean(times[mname]):.2f}s | {np.mean(mems[mname]):.1f}MB"
            )
            rows.append(
                {
                    "dataset": ds,
                    "model": mname,
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                    "params": params[mname],
                    "train_time_s": round(float(np.mean(times[mname])), 4),
                    "peak_mem_mb": round(float(np.mean(mems[mname])), 2),
                    "splits": ";".join(f"{v:.4f}" for v in vals),
                }
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 4: Comprehensive Similarity Separation Diagnostics (R3 Major #5)
# ---------------------------------------------------------------------------
def run_task_sim_diagnostics(args, device: str):
    datasets = args.datasets or [
        "cora",
        "roman-empire",
        "amazon-ratings",
        "minesweeper",
    ]
    out_csv = "results/r3_supp_sim_diagnostics.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        data, _, _ = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        tr_m = splits[0][0]
        clean_pairs = _undirected_unique_pairs(data.edge_index, data.num_nodes)
        clean_codes = set(
            (
                clean_pairs[0].numpy().astype(np.int64) * data.num_nodes
                + clean_pairs[1].numpy().astype(np.int64)
            ).tolist()
        )

        set_seed(args.seed)
        h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
        clean_sim_ref = (
            compute_edge_cosine(clean_pairs.to(device), h_warm).cpu().numpy()
        )
        mu_clean = float(clean_sim_ref.mean())

        corruptions = [
            (
                "random_40",
                inject_random_noise_edges(
                    data.edge_index, data.num_nodes, noise_ratio=0.40, seed=args.seed
                ),
            ),
            (
                "dice_40",
                inject_dice_attack(
                    data.edge_index, data.y, data.num_nodes, 0.40, seed=args.seed
                ),
            ),
            (
                "margin_hub_40",
                inject_surrogate_grad_edge_attack(
                    data.x,
                    data.edge_index,
                    data.y,
                    tr_m,
                    data.num_nodes,
                    0.40,
                    seed=args.seed,
                    device=device,
                ),
            ),
            (
                "prbcd_10",
                inject_prbcd_pgd_topology_attack(
                    data.x,
                    data.edge_index,
                    data.y,
                    tr_m,
                    data.num_nodes,
                    budget_ratio=0.10,
                    seed=args.seed,
                    device=device,
                ),
            ),
        ]

        for cname, ei_cor in corruptions:
            cor_pairs = _undirected_unique_pairs(ei_cor, data.num_nodes)
            sim_all = compute_edge_cosine(cor_pairs.to(device), h_warm).cpu().numpy()
            mu_all = float(sim_all.mean())

            codes = cor_pairs[0].numpy().astype(np.int64) * data.num_nodes + cor_pairs[
                1
            ].numpy().astype(np.int64)
            is_clean = np.array([c in clean_codes for c in codes], dtype=bool)
            s_clean = sim_all[is_clean]
            s_noise = sim_all[~is_clean]

            if len(s_noise) == 0 or len(s_clean) == 0:
                continue

            labels = is_clean.astype(np.int32)
            auroc = float(roc_auc_score(labels, sim_all))
            # Fraction of noisy edges whose similarity exceeds the clean median
            overlap = float((s_noise >= np.median(s_clean)).mean())

            row = {
                "dataset": ds,
                "corruption": cname,
                "n_clean_edges": int(len(s_clean)),
                "n_added_noise_edges": int(len(s_noise)),
                "mean_clean": round(float(s_clean.mean()), 4),
                "std_clean": round(float(s_clean.std()), 4),
                "q10_clean": round(float(np.quantile(s_clean, 0.10)), 4),
                "q50_clean": round(float(np.quantile(s_clean, 0.50)), 4),
                "q90_clean": round(float(np.quantile(s_clean, 0.90)), 4),
                "mean_noise": round(float(s_noise.mean()), 4),
                "std_noise": round(float(s_noise.std()), 4),
                "q10_noise": round(float(np.quantile(s_noise, 0.10)), 4),
                "q50_noise": round(float(np.quantile(s_noise, 0.50)), 4),
                "q90_noise": round(float(np.quantile(s_noise, 0.90)), 4),
                "mean_gap": round(float(s_clean.mean() - s_noise.mean()), 4),
                "delta_mu": round(mu_all - mu_clean, 4),
                "auroc_clean_vs_noise": round(auroc, 4),
                "noise_above_clean_median": round(overlap, 4),
            }
            rows.append(row)
            print(
                f"[sim_diag] {ds:14s} | {cname:13s} | gap={row['mean_gap']:+.4f} | "
                f"d_mu={row['delta_mu']:+.4f} | AUROC={row['auroc_clean_vs_noise']:.4f} | "
                f"overlap={row['noise_above_clean_median']:.3f}"
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 5: Missing Clean H2GCN-Lite Low-Label Rows for Table 7 (R3 Minor #3)
# ---------------------------------------------------------------------------
def run_task_h2gcn_clean_lowlabel(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    ratios = [0.05, 0.10, 0.20, 0.48]
    out_csv = "results/r3_supp_h2gcn_clean_lowlabel.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        x, y = data.x.to(device), data.y.to(device)
        adj_no_loop = build_sym_norm_adj(
            data.edge_index, data.num_nodes, add_loops=False, device=device
        )

        for tr_ratio in ratios:
            splits = generate_splits(
                data.y,
                num_splits=args.num_splits,
                train_ratio=tr_ratio,
                val_ratio=0.20,
                seed=args.seed,
            )
            vals = []
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)
                set_seed(args.seed + sid)
                m = H2GCNLite(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]).to(
                    device
                )
                sc, _ = train_and_eval(
                    m,
                    lambda: m(x, adj_no_loop),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                vals.append(sc)
            print(
                f"[h2gcn_clean_low] {ds:12s} | ratio={int(tr_ratio * 100):2d}% | "
                f"H2GCN-Lite: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%"
            )
            rows.append(
                {
                    "dataset": ds,
                    "train_ratio": tr_ratio,
                    "noise_ratio": 0.0,
                    "model": "H2GCN-Lite",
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


def main():
    parser = argparse.ArgumentParser(
        description="KBS R3 Targeted Supplementary Experiments"
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        choices=[
            "all",
            "backbone_pruning",
            "pgd_and_feat_attack",
            "variants_clean",
            "sim_diagnostics",
            "h2gcn_clean_lowlabel",
        ],
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    tasks = (
        [
            "backbone_pruning",
            "pgd_and_feat_attack",
            "variants_clean",
            "sim_diagnostics",
            "h2gcn_clean_lowlabel",
        ]
        if "all" in args.tasks
        else args.tasks
    )
    dispatch = {
        "backbone_pruning": run_task_backbone_pruning,
        "pgd_and_feat_attack": run_task_pgd_and_feat_attack,
        "variants_clean": run_task_variants_clean,
        "sim_diagnostics": run_task_sim_diagnostics,
        "h2gcn_clean_lowlabel": run_task_h2gcn_clean_lowlabel,
    }
    for task in tasks:
        print(f"\n================ Running R3 task: {task} ================")
        dispatch[task](args, args.device)
    print(f"\nAll requested R3 tasks completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
