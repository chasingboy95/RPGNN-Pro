"""KBS Major-Revision Supplementary Experiments for ParityGNN.

Directly addresses the 4-reviewer blind peer-review consensus:
  1. [soft_parity]  Unifying soft purification with parity decoupling (odd/even on P_soft)
                    under 40% & 60% random noise AND targeted cross-class edge noise,
                    with paired Wilcoxon/t-test against w/o Soft-Purified.
  2. [baselines]    Strong modern controls: APPNP, GCN+Res+LN, GraphSAGE+Res+LN
                    under the exact unified 10-split protocol (mean ± std).
  3. [dense_topm]   Tolokers (avg degree ~88.3) Top-M sensitivity M in {16, 32, 64, 128, 256}.
  4. [homo_T_alpha] Homophilic graphs (Cora/Citeseer/Pubmed):
                    (a) T in {10, 20, 30} at alpha=0.15;
                    (b) Global fixed alpha=0.50 (removing regime prior).
  5. [main_stats]   Unified 11-dataset 10-split ParityGNN run exporting per-split scores
                    + mean ± std to eliminate cross-table drift.

Usage:
  python -u -m experiments.run_kbs_revision --tasks all
  python -u -m experiments.run_kbs_revision --tasks soft_parity baselines
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon
from torch_geometric.nn import APPNP as PyGAPPNP
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

from src.config import ALL_DATASETS, get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import (
    get_peak_mem_mb,
    reset_mem_stats,
    set_seed,
    sync_device,
    train_and_eval,
)
from src.graph_ops import inject_random_noise_edges
from src.model import ParityGNN
from src.operators import (
    _extract_topm_sparse,
    compute_edge_cosine,
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_or_build_operators,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


# ---------------------------------------------------------------------------
# 1. Targeted Cross-Class (Adversarial-Style Heterophilic) Noise Injection
# ---------------------------------------------------------------------------
def inject_targeted_cross_class_noise(
    edge_index: torch.Tensor,
    y: torch.Tensor,
    num_nodes: int,
    noise_ratio: float,
    seed: int = 42,
) -> torch.Tensor:
    """Inject round(noise_ratio * |E|) unique undirected edges strictly between different classes."""
    orig_device = edge_index.device
    ei_clean, _ = remove_self_loops(edge_index.detach().cpu())
    ei_clean = coalesce(
        to_undirected(ei_clean, num_nodes=num_nodes), num_nodes=num_nodes
    )
    if noise_ratio <= 0.0 or num_nodes < 2:
        return ei_clean.to(orig_device)

    src = ei_clean[0].numpy()
    dst = ei_clean[1].numpy()
    mask_upper = src < dst
    u_exist = src[mask_upper].astype(np.int64)
    v_exist = dst[mask_upper].astype(np.int64)

    target_new = int(round(noise_ratio * len(u_exist)))
    if target_new <= 0:
        return ei_clean.to(orig_device)

    existing_codes = set((u_exist * num_nodes + v_exist).tolist())
    added_codes = set()
    y_np = y.detach().cpu().numpy()
    rng = np.random.default_rng(seed + int(round(noise_ratio * 1000)) + 777)

    added_u, added_v = [], []
    batch = max(1024, target_new * 4)
    while len(added_u) < target_new:
        a = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        b = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        valid = (a != b) & (y_np[a] != y_np[b])
        if not np.any(valid):
            break
        lo = np.minimum(a[valid], b[valid])
        hi = np.maximum(a[valid], b[valid])
        codes = lo * num_nodes + hi
        for u, v, c in zip(lo.tolist(), hi.tolist(), codes.tolist()):
            if c not in existing_codes and c not in added_codes:
                added_codes.add(c)
                added_u.append(u)
                added_v.append(v)
                if len(added_u) == target_new:
                    break

    noise_u = torch.tensor(added_u, dtype=torch.long)
    noise_v = torch.tensor(added_v, dtype=torch.long)
    noise_edges = torch.stack(
        [torch.cat([noise_u, noise_v]), torch.cat([noise_v, noise_u])], dim=0
    )
    noisy_ei = coalesce(
        torch.cat([ei_clean, noise_edges], dim=1), num_nodes=num_nodes
    )
    return noisy_ei.to(orig_device)


# ---------------------------------------------------------------------------
# 2. Weighted Parity RWR (matches src/operators.py column-stochastic convention)
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_weighted_parity_rwr(
    edge_index: torch.Tensor,
    num_nodes: int,
    edge_weight: Optional[torch.Tensor] = None,
    alpha: float = 0.5,
    num_iters: int = 10,
    top_m: int = 32,
    zero_diag: bool = True,
    chunk_size: int = 1024,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (Pi_odd, Pi_even) Top-M sparse RWR operators over weighted transition matrix P_soft.

    Follows the exact column-stochastic transition and chunked extraction convention
    of src/operators.py:compute_parity_rwr_topm & compute_soft_purified_rwr_topm.
    """
    ei = edge_index.to(device)
    ew = edge_weight.to(device) if edge_weight is not None else None
    ei, ew = remove_self_loops(ei, ew)
    if ei.size(1) == 0:
        empty = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            (num_nodes, num_nodes),
            device=device,
        ).coalesce()
        return empty, empty

    if ew is None:
        ew = torch.ones(ei.size(1), dtype=torch.float32, device=device)

    col = ei[1]
    deg_w = torch.zeros(num_nodes, dtype=ew.dtype, device=device)
    deg_w.index_add_(0, col, ew)
    val = ew / deg_w[col].clamp(min=1e-12)
    P_w = torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=device
    ).coalesce()

    m = min(top_m, num_nodes)
    odd_r, odd_c, odd_v = [], [], []
    even_r, even_c, even_v = [], [], []

    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        bs = end - start

        R = torch.zeros((num_nodes, bs), dtype=torch.float32, device=device)
        R[
            torch.arange(start, end, device=device),
            torch.arange(bs, device=device),
        ] = 1.0
        R_odd = torch.zeros_like(R)
        R_even = torch.zeros_like(R)

        weight = 1.0
        for step in range(1, num_iters + 1):
            R = torch.sparse.mm(P_w, R)
            weight *= 1.0 - alpha
            if step % 2 == 1:
                R_odd.add_(R, alpha=weight)
            else:
                R_even.add_(R, alpha=weight)

        r, c, v = _extract_topm_sparse(R_odd, start, end, m, zero_diag=zero_diag)
        odd_r.append(r)
        odd_c.append(c)
        odd_v.append(v)

        r, c, v = _extract_topm_sparse(R_even, start, end, m, zero_diag=zero_diag)
        even_r.append(r)
        even_c.append(c)
        even_v.append(v)

    def _pack(rs, cs, vs):
        idx = torch.stack([torch.cat(rs), torch.cat(cs)], dim=0)
        return torch.sparse_coo_tensor(
            idx, torch.cat(vs), (num_nodes, num_nodes), device=device
        ).coalesce()

    return _pack(odd_r, odd_c, odd_v), _pack(even_r, even_c, even_v)


# ---------------------------------------------------------------------------
# 3. Strong Modern Control Baselines (APPNP, GCN+Res+LN, GraphSAGE+Res+LN)
# ---------------------------------------------------------------------------
class APPNPNet(nn.Module):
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
        self.prop = PyGAPPNP(K=K, alpha=alpha, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        return self.prop(x, edge_index)


class GCNResLN(nn.Module):
    """Platonov et al. (2023) strong control: GCN with residual connections and LayerNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        num_layers: int = 2,
    ):
        super().__init__()
        self.input_lin = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            [GCNConv(hidden_dim, hidden_dim, cached=True) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.out_lin = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.input_lin(h))
        for conv, norm in zip(self.convs, self.norms):
            h_res = h
            h = norm(h)
            h = F.relu(conv(h, edge_index))
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = h + h_res
        return self.out_lin(h)


class SAGEResLN(nn.Module):
    """Platonov et al. (2023) strong control: GraphSAGE with residual connections and LayerNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        num_layers: int = 2,
    ):
        super().__init__()
        self.input_lin = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            [SAGEConv(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.out_lin = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.input_lin(h))
        for conv, norm in zip(self.convs, self.norms):
            h_res = h
            h = norm(h)
            h = F.relu(conv(h, edge_index))
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = h + h_res
        return self.out_lin(h)


def _paired_pvals(a: List[float], b: List[float]) -> Tuple[float, float]:
    if len(a) < 2:
        return float("nan"), float("nan")
    t_p = float(ttest_rel(a, b).pvalue)
    try:
        w_p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        w_p = 1.0
    return t_p, w_p


# ---------------------------------------------------------------------------
# Task 1: Soft-Parity vs Full vs No-Pur under Random (40%/60%) & Targeted Noise
# ---------------------------------------------------------------------------
def run_task_soft_parity(args, device: str):
    datasets = args.datasets or ["roman-empire", "amazon-ratings", "cora"]
    settings = [
        ("random", 0.4),
        ("random", 0.6),
        ("targeted_cross_class", 0.4),
    ]
    out_csv = "results/rev_soft_parity_noise.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)

        for noise_type, ratio in settings:
            if noise_type == "random":
                ei = inject_random_noise_edges(
                    data.edge_index, data.num_nodes, ratio, seed=args.seed
                )
            else:
                ei = inject_targeted_cross_class_noise(
                    data.edge_index, data.y, data.num_nodes, ratio, seed=args.seed
                )
            ei_clean, _ = remove_self_loops(ei.to(device))

            scores = {
                "full": [],
                "no_pur": [],
                "soft_parity_only": [],
                "soft_parity_plus_raw": [],
            }
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                op_dict = get_or_build_operators(
                    dataset_name=f"{ds}_{noise_type}{int(ratio * 100)}",
                    split_id=sid,
                    edge_index=ei,
                    x=data.x,
                    y=data.y,
                    tr_mask=tr_m,
                    num_nodes=data.num_nodes,
                    alpha=hp["alpha"],
                    temp=hp["temp"],
                    top_m=hp["top_m"],
                    zero_diag=True,
                    soft_mode="soft",
                    need_all=False,
                    cache_dir=args.cache_dir,
                    use_cache=not args.no_cache,
                    device=device,
                    show_progress=False,
                )
                # Build soft-weighted parity channels (odd & even on P_soft)
                set_seed(args.seed + sid)
                h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
                sim = compute_edge_cosine(ei_clean, h_warm)
                w_soft = torch.sigmoid(
                    (sim - sim.mean()) / max(hp["temp"], 1e-6)
                )
                sp_odd, sp_even = build_weighted_parity_rwr(
                    ei_clean,
                    data.num_nodes,
                    edge_weight=w_soft,
                    alpha=hp["alpha"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    device=device,
                )

                variant_ops = {
                    "full": [op_dict["odd"], op_dict["even"], op_dict["pur"]],
                    "no_pur": [op_dict["odd"], op_dict["even"]],
                    "soft_parity_only": [sp_odd, sp_even],
                    "soft_parity_plus_raw": [
                        op_dict["odd"],
                        op_dict["even"],
                        sp_odd,
                        sp_even,
                    ],
                }
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)
                for vname, ops in variant_ops.items():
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
                        lambda: m(x, ops),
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

            for vname, sc_list in scores.items():
                tp, wp = (
                    _paired_pvals(sc_list, scores["no_pur"])
                    if vname != "no_pur"
                    else (1.0, 1.0)
                )
                print(
                    f"[soft_parity] {ds:14s} | {noise_type:20s} {int(ratio * 100)}% | "
                    f"{vname:20s}: {np.mean(sc_list):6.2f} ± {np.std(sc_list):.2f}% "
                    f"(p_t={tp:.4f}, p_w={wp:.4f})"
                )
                rows.append(
                    {
                        "dataset": ds,
                        "noise_type": noise_type,
                        "noise_ratio": ratio,
                        "variant": vname,
                        "mean": round(float(np.mean(sc_list)), 4),
                        "std": round(float(np.std(sc_list)), 4),
                        "pval_ttest_vs_nopur": round(tp, 5)
                        if not np.isnan(tp)
                        else "",
                        "pval_wilcoxon_vs_nopur": round(wp, 5)
                        if not np.isnan(wp)
                        else "",
                    }
                )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 2: Strong Modern Control Baselines (APPNP, GCN+Res+LN, GraphSAGE+Res+LN)
# ---------------------------------------------------------------------------
def run_task_baselines(args, device: str):
    datasets = args.datasets or [
        "roman-empire",
        "amazon-ratings",
        "minesweeper",
        "tolokers",
        "cora",
        "citeseer",
        "pubmed",
    ]
    out_csv = "results/rev_strong_baselines.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y, ei = data.x.to(device), data.y.to(device), data.edge_index.to(device)

        builders = {
            "APPNP": lambda: APPNPNet(
                in_dim,
                hp["hidden"],
                out_dim,
                dropout=hp["dropout"],
                K=10,
                alpha=hp["alpha"],
            ),
            "GCN+Res+LN": lambda: GCNResLN(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], num_layers=2
            ),
            "GraphSAGE+Res+LN": lambda: SAGEResLN(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], num_layers=2
            ),
        }
        for mname, fn in builders.items():
            sc_list, t_list = [], []
            reset_mem_stats(device)
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                model = fn().to(device)
                sc, ts = train_and_eval(
                    model,
                    lambda: model(x, ei),
                    y,
                    tr_m.to(device),
                    va_m.to(device),
                    te_m.to(device),
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                sc_list.append(sc)
                t_list.append(ts)
            mem = get_peak_mem_mb(device)
            print(
                f"[baselines] {ds:14s} | {mname:18s}: {np.mean(sc_list):6.2f} ± "
                f"{np.std(sc_list):.2f}% | {np.mean(t_list):.2f}s | {mem:.1f} MB"
            )
            rows.append(
                {
                    "dataset": ds,
                    "model": mname,
                    "mean": round(float(np.mean(sc_list)), 4),
                    "std": round(float(np.std(sc_list)), 4),
                    "avg_train_s": round(float(np.mean(t_list)), 3),
                    "peak_mem_mb": mem,
                    "splits": ";".join(f"{v:.4f}" for v in sc_list),
                }
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 3: Dense Graph (Tolokers) Top-M Sensitivity M in {16, 32, 64, 128, 256}
# ---------------------------------------------------------------------------
def run_task_dense_topm(args, device: str):
    ds = "tolokers"
    hp = get_hparams(ds)
    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    x, y = data.x.to(device), data.y.to(device)
    out_csv = "results/rev_tolokers_topm.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for top_m in [16, 32, 64, 128, 256]:
        sc_list, t_list = [], []
        reset_mem_stats(device)
        for sid, (tr_m, va_m, te_m) in enumerate(splits):
            set_seed(args.seed + sid)
            op_dict = get_or_build_operators(
                dataset_name=ds,
                split_id=sid,
                edge_index=data.edge_index,
                x=data.x,
                y=data.y,
                tr_mask=tr_m,
                num_nodes=data.num_nodes,
                alpha=hp["alpha"],
                temp=hp["temp"],
                top_m=top_m,
                zero_diag=True,
                soft_mode="soft",
                need_all=False,
                cache_dir=args.cache_dir,
                use_cache=not args.no_cache,
                device=device,
                show_progress=False,
            )
            ops = [op_dict["odd"], op_dict["even"], op_dict["pur"]]
            m = ParityGNN(
                in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]
            ).to(device)
            sc, ts = train_and_eval(
                m,
                lambda: m(x, ops),
                y,
                tr_m.to(device),
                va_m.to(device),
                te_m.to(device),
                lr=hp["lr"],
                wd=hp["wd"],
                epochs=args.epochs,
                is_binary=True,
            )
            sc_list.append(sc)
            t_list.append(ts)
        mem = get_peak_mem_mb(device)
        print(
            f"[dense_topm] tolokers M={top_m:3d}: {np.mean(sc_list):6.2f} ± "
            f"{np.std(sc_list):.2f}% | {np.mean(t_list):.2f}s | {mem:.1f} MB"
        )
        rows.append(
            {
                "dataset": ds,
                "top_m": top_m,
                "mean": round(float(np.mean(sc_list)), 4),
                "std": round(float(np.std(sc_list)), 4),
                "avg_train_s": round(float(np.mean(t_list)), 3),
                "peak_mem_mb": mem,
            }
        )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 4: Homophilic T in {10, 20, 30} at alpha=0.15 + Global alpha=0.50
# ---------------------------------------------------------------------------
def run_task_homo_t_alpha(args, device: str):
    datasets = args.datasets or ["cora", "citeseer", "pubmed"]
    configs = [(0.15, 10), (0.15, 20), (0.15, 30), (0.50, 10)]
    out_csv = "results/rev_homo_T_alpha.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)

        for alpha, T in configs:
            sc_list = []
            if T != 10:
                odd_op, even_op, _ = compute_parity_rwr_topm(
                    data.edge_index,
                    data.num_nodes,
                    alpha=alpha,
                    num_iters=T,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    need_all=False,
                    device=device,
                    show_progress=False,
                )
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                if T == 10:
                    op_dict = get_or_build_operators(
                        dataset_name=ds,
                        split_id=sid,
                        edge_index=data.edge_index,
                        x=data.x,
                        y=data.y,
                        tr_mask=tr_m,
                        num_nodes=data.num_nodes,
                        alpha=alpha,
                        temp=hp["temp"],
                        top_m=hp["top_m"],
                        zero_diag=True,
                        soft_mode="soft",
                        need_all=False,
                        cache_dir=args.cache_dir,
                        use_cache=not args.no_cache,
                        device=device,
                        show_progress=False,
                    )
                    ops = [op_dict["odd"], op_dict["even"], op_dict["pur"]]
                else:
                    h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
                    pur_op = compute_soft_purified_rwr_topm(
                        data.edge_index,
                        h_warm,
                        data.num_nodes,
                        alpha=alpha,
                        temp=hp["temp"],
                        num_iters=T,
                        top_m=hp["top_m"],
                        zero_diag=True,
                        soft_mode="soft",
                        device=device,
                        show_progress=False,
                    )
                    ops = [odd_op, even_op, pur_op]

                set_seed(args.seed + sid)
                m = ParityGNN(
                    in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]
                ).to(device)
                sc, _ = train_and_eval(
                    m,
                    lambda: m(x, ops),
                    y,
                    tr_m.to(device),
                    va_m.to(device),
                    te_m.to(device),
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=False,
                )
                sc_list.append(sc)
            print(
                f"[homo_T_alpha] {ds:10s} alpha={alpha:.2f} T={T:2d}: "
                f"{np.mean(sc_list):6.2f} ± {np.std(sc_list):.2f}%"
            )
            rows.append(
                {
                    "dataset": ds,
                    "alpha": alpha,
                    "T": T,
                    "mean": round(float(np.mean(sc_list)), 4),
                    "std": round(float(np.std(sc_list)), 4),
                }
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 5: Unified 11-Dataset ParityGNN Main Stats (Per-Split + Mean ± Std)
# ---------------------------------------------------------------------------
def run_task_main_stats(args, device: str):
    datasets = args.datasets or list(ALL_DATASETS)
    out_csv = "results/rev_main_11datasets_full_stats.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)
        sc_list, pre_list, tr_list = [], [], []
        reset_mem_stats(device)

        for sid, (tr_m, va_m, te_m) in enumerate(splits):
            set_seed(args.seed + sid)
            sync_device(device)
            t0 = time.perf_counter()
            op_dict = get_or_build_operators(
                dataset_name=ds,
                split_id=sid,
                edge_index=data.edge_index,
                x=data.x,
                y=data.y,
                tr_mask=tr_m,
                num_nodes=data.num_nodes,
                alpha=hp["alpha"],
                temp=hp["temp"],
                top_m=hp["top_m"],
                zero_diag=True,
                soft_mode="soft",
                need_all=False,
                cache_dir=args.cache_dir,
                use_cache=not args.no_cache,
                device=device,
                show_progress=False,
            )
            ops = [op_dict["odd"], op_dict["even"], op_dict["pur"]]
            sync_device(device)
            pre_list.append(time.perf_counter() - t0)

            m = ParityGNN(
                in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]
            ).to(device)
            sc, ts = train_and_eval(
                m,
                lambda: m(x, ops),
                y,
                tr_m.to(device),
                va_m.to(device),
                te_m.to(device),
                lr=hp["lr"],
                wd=hp["wd"],
                epochs=args.epochs,
                is_binary=is_bin,
            )
            sc_list.append(sc)
            tr_list.append(ts)

        mem = get_peak_mem_mb(device)
        print(
            f"[main_stats] {ds:14s}: {np.mean(sc_list):6.2f} ± "
            f"{np.std(sc_list):.2f}% | Mem: {mem:.1f} MB"
        )
        rows.append(
            {
                "dataset": ds,
                "metric": "ROC-AUC" if is_bin else "Accuracy",
                "mean": round(float(np.mean(sc_list)), 4),
                "std": round(float(np.std(sc_list)), 4),
                "avg_pre_s": round(float(np.mean(pre_list)), 3),
                "avg_train_s": round(float(np.mean(tr_list)), 3),
                "peak_mem_mb": mem,
                "splits": ";".join(f"{v:.4f}" for v in sc_list),
            }
        )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        choices=[
            "all",
            "soft_parity",
            "baselines",
            "dense_topm",
            "homo_T_alpha",
            "main_stats",
        ],
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--no_cache", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running KBS revision experiments on device={device} | tasks={args.tasks}")
    selected = (
        ["soft_parity", "baselines", "dense_topm", "homo_T_alpha", "main_stats"]
        if "all" in args.tasks
        else args.tasks
    )
    dispatch = {
        "soft_parity": run_task_soft_parity,
        "baselines": run_task_baselines,
        "dense_topm": run_task_dense_topm,
        "homo_T_alpha": run_task_homo_t_alpha,
        "main_stats": run_task_main_stats,
    }
    for task in selected:
        print(f"\n================ TASK: {task} ================")
        dispatch[task](args, device)


if __name__ == "__main__":
    main()
