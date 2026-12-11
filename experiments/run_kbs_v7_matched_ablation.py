"""KBS v7 Matched-Budget Parity Ablation & Self-Loop-Free GCN Std (~1 min on RTX 2080 Ti).

  1. results/v7_matched_parity_ablation.csv
     - Roman-Empire & Minesweeper (10 splits):
       * ParityGNN (Full, M=32+32, 4d): odd(32) + even(32) + pur(32)
       * Merged All (M=32, 3d):         all(32) + pur(32)
       * Merged All (M=64, 3d):         all(64) + pur(32)
       * Merged All (M=64 dup, 4d):     all(64) + all(64) + pur(32)
       * Rank-Split All (M=32+32, 4d):  all(rank 1..32) + all(rank 33..64) + pur(32)
  2. results/v7_gcn_noselfloop_std.csv
     - 10-split mean +/- std for self-loop-free GCN (add_self_loops=False) across all 11 datasets.
"""

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import degree, remove_self_loops

from src.config import ALL_DATASETS, get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import count_params, set_seed, train_and_eval
from src.model import ParityGNN
from src.operators import (
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


def build_all_rwr_rank_split(
    edge_index: torch.Tensor,
    num_nodes: int,
    alpha: float = 0.5,
    num_iters: int = 10,
    m_each: int = 32,
    zero_diag: bool = True,
    chunk_size: int = 1024,
    device: str = "cuda",
):
    """Compute all-hop RWR split into Top-[1..m_each] and Top-[m_each+1..2*m_each] sparse ops."""
    ei, _ = remove_self_loops(edge_index.to(device))
    row, col = ei[0], ei[1]
    deg = degree(row, num_nodes, dtype=torch.float32).clamp(min=1.0)
    w = 1.0 / deg[row]
    P = torch.sparse_coo_tensor(ei, w, (num_nodes, num_nodes), device=device).coalesce()
    PT = P.transpose(0, 1).coalesce()

    m_tot = 2 * m_each
    r1_rows, r1_cols, r1_vals = [], [], []
    r2_rows, r2_cols, r2_vals = [], [], []

    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        bs = end - start
        cur = torch.zeros((num_nodes, bs), device=device, dtype=torch.float32)
        cur[torch.arange(start, end, device=device), torch.arange(bs, device=device)] = 1.0
        acc = torch.zeros_like(cur)
        factor = 1.0
        for _ in range(1, num_iters + 1):
            cur = torch.sparse.mm(PT, cur)
            factor *= (1.0 - alpha)
            acc.add_(cur, alpha=factor)

        R = acc.t()
        if zero_diag:
            R[torch.arange(bs, device=device), torch.arange(start, end, device=device)] = 0.0

        k_eff = min(m_tot, num_nodes)
        vals, idx = torch.topk(R, k=k_eff, dim=1)
        pos_mask = vals > 1e-12

        # Band 1: ranks 0..m_each-1
        v1 = vals[:, :m_each] * pos_mask[:, :m_each]
        i1 = idx[:, :m_each]
        s1 = v1.sum(dim=1, keepdim=True).clamp(min=1e-12)
        v1 = v1 / s1
        m1 = v1 > 1e-12
        rr1 = torch.arange(start, end, device=device).unsqueeze(1).expand_as(i1)[m1]
        r1_rows.append(rr1)
        r1_cols.append(i1[m1])
        r1_vals.append(v1[m1])

        # Band 2: ranks m_each..2*m_each-1
        v2 = vals[:, m_each:k_eff] * pos_mask[:, m_each:k_eff]
        i2 = idx[:, m_each:k_eff]
        s2 = v2.sum(dim=1, keepdim=True).clamp(min=1e-12)
        v2 = v2 / s2
        m2 = v2 > 1e-12
        rr2 = torch.arange(start, end, device=device).unsqueeze(1).expand_as(i2)[m2]
        r2_rows.append(rr2)
        r2_cols.append(i2[m2])
        r2_vals.append(v2[m2])

    op1 = torch.sparse_coo_tensor(
        torch.stack([torch.cat(r1_rows), torch.cat(r1_cols)], dim=0),
        torch.cat(r1_vals),
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()
    op2 = torch.sparse_coo_tensor(
        torch.stack([torch.cat(r2_rows), torch.cat(r2_cols)], dim=0),
        torch.cat(r2_vals),
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()
    return op1, op2


def run_matched_parity_ablation(device: str):
    out_csv = "results/v7_matched_parity_ablation.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in ["roman-empire", "minesweeper"]:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=10, seed=42)
        x, y = data.x.to(device), data.y.to(device)

        odd32, even32, all32 = compute_parity_rwr_topm(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=10, top_m=32, zero_diag=True, device=device
        )
        _, _, all64 = compute_parity_rwr_topm(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=10, top_m=64, zero_diag=True, device=device
        )
        all_r1, all_r2 = build_all_rwr_rank_split(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=10, m_each=32, zero_diag=True, device=device
        )

        pur_ops = []
        for s, (tr_m, _, _) in enumerate(splits):
            set_seed(42 + s)
            h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
            pur_op = compute_soft_purified_rwr_topm(
                data.edge_index, h_warm, data.num_nodes, alpha=hp["alpha"],
                temp=hp["temp"], num_iters=10, top_m=32, zero_diag=True, device=device
            )
            pur_ops.append(pur_op)

        configs = [
            ("ParityGNN (Full, M=32+32, 4d)",  lambda p: [odd32, even32, p]),
            ("Merged All (M=32, 3d)",          lambda p: [all32, p]),
            ("Merged All (M=64, 3d)",          lambda p: [all64, p]),
            ("Merged All (M=64 dup, 4d)",      lambda p: [all64, all64, p]),
            ("Rank-Split All (M=32+32, 4d)",   lambda p: [all_r1, all_r2, p]),
        ]

        for name, op_fn in configs:
            scores = []
            n_params = 0
            for s, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(42 + s)
                ops = op_fn(pur_ops[s])
                m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=len(ops), dropout=hp["dropout"]).to(device)
                n_params = count_params(m)
                sc, _ = train_and_eval(
                    m, lambda: m(x, ops), y,
                    tr_m.to(device), va_m.to(device), te_m.to(device),
                    lr=hp["lr"], wd=hp["wd"], epochs=300, is_binary=is_bin
                )
                scores.append(sc * 100.0)
            mean_s = float(np.mean(scores))
            std_s = float(np.std(scores))
            rows.append({
                "dataset": ds,
                "variant": name,
                "params": n_params,
                "mean": round(mean_s, 4),
                "std": round(std_s, 4),
                "splits": ";".join(f"{v:.4f}" for v in scores),
            })
            print(f"[matched_parity] {ds:12s} | {name:30s} | params={n_params:6d} | {mean_s:.2f} +/- {std_s:.2f}")

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


class GCNNoSelfLoop(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim, cached=True, add_self_loops=False)
        self.conv2 = GCNConv(hidden_dim, out_dim, cached=True, add_self_loops=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


def run_gcn_noselfloop_stds(device: str):
    out_csv = "results/v7_gcn_noselfloop_std.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in ALL_DATASETS:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=10, seed=42)
        ei, _ = remove_self_loops(data.edge_index)
        x, y, ei = data.x.to(device), data.y.to(device), ei.to(device)

        scores = []
        for s, (tr_m, va_m, te_m) in enumerate(splits):
            set_seed(42 + s)
            m = GCNNoSelfLoop(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]).to(device)
            sc, _ = train_and_eval(
                m, lambda: m(x, ei), y,
                tr_m.to(device), va_m.to(device), te_m.to(device),
                lr=hp["lr"], wd=hp["wd"], epochs=300, is_binary=is_bin
            )
            scores.append(sc * 100.0)
        mean_s, std_s = float(np.mean(scores)), float(np.std(scores))
        rows.append({
            "dataset": ds,
            "model": "GCN (no self-loop)",
            "mean": round(mean_s, 4),
            "std": round(std_s, 4),
            "splits": ";".join(f"{v:.4f}" for v in scores),
        })
        print(f"[gcn_noself] {ds:14s} | {mean_s:.2f} +/- {std_s:.2f}")

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_matched_parity_ablation(device)
    run_gcn_noselfloop_stds(device)
