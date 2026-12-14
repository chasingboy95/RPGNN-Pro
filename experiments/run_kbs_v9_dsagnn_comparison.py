"""KBS v9 DSA-GNN (EONet) vs. ParityGNN 2-Graph Comparison (~2-3 min on RTX 2080 Ti).

Head-to-head comparison against DSA-GNN (https://github.com/gzhuDuan/DSAGNN,
exact author EvenNetLayer / OddNetLayer / EONet) on `roman-empire` and
`minesweeper` using the exact same 10 splits:
  1. 10-split accuracy / ROC-AUC (mean ± std):
       - ParityGNN (Full, Cached)
       - DSA-GNN (Matched K=10, a=hp['alpha'], same hidden/lr/wd/dropout)
       - DSA-GNN (Val-Tuned on Split 0 across author hyperparameter grid)
  2. Efficiency & GPU memory profile (one-time precomputation s, ms/epoch,
     300-epoch cached vs. cold-start wall-clock time, peak GPU MB, params).

Outputs:
  - results/v9_dsagnn_comparison.csv
"""

import csv
import gc
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
from torch.nn.parameter import Parameter
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree, get_laplacian, remove_self_loops

from src.config import get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import count_params, set_seed, train_and_eval
from src.model import ParityGNN
from src.operators import (
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


class EvenNetLayer(MessagePassing):
    def __init__(self, K: int, alpha: float):
        super().__init__()
        self.max_order = K if K % 2 == 0 else K - 1
        self.K = (self.max_order // 2) + 1
        self.alpha = alpha
        self.weight = Parameter(
            torch.tensor(
                [alpha * (1.0 - alpha) ** (2 * k) for k in range(self.K)],
                dtype=torch.float32,
            )
        )

    def reset_parameters(self):
        with torch.no_grad():
            for k in range(self.K):
                self.weight.data[k] = self.alpha * (1.0 - self.alpha) ** (2 * k)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight=None):
        edge_index2, norm2 = get_laplacian(
            edge_index,
            edge_weight,
            normalization="sym",
            dtype=x.dtype,
            num_nodes=x.size(self.node_dim),
        )
        edge_index3, norm3 = add_self_loops(
            edge_index2,
            -norm2,
            fill_value=1.0,
            num_nodes=x.size(self.node_dim),
        )
        output = x * self.weight[0]
        current_x = x
        for k in range(1, self.K):
            for _ in range(2):
                current_x = self.propagate(edge_index3, x=current_x, norm=norm3)
            output = output + self.weight[k] * current_x
        return output

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class OddNetLayer(MessagePassing):
    def __init__(self, K: int, alpha: float):
        super().__init__()
        self.alpha = alpha
        self.max_order = K if K % 2 == 1 else K - 1
        self.K = (self.max_order + 1) // 2
        self.weight = Parameter(
            torch.tensor(
                [alpha * (1.0 - alpha) ** (2 * k + 1) for k in range(self.K + 1)],
                dtype=torch.float32,
            )
        )
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            for k in range(len(self.weight)):
                if k == 0:
                    self.weight.data[k] = self.alpha
                else:
                    order = 2 * (k - 1) + 1
                    self.weight.data[k] = self.alpha * (1.0 - self.alpha) ** order

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight=None):
        edge_index2, norm2 = get_laplacian(
            edge_index,
            edge_weight,
            normalization="sym",
            dtype=x.dtype,
            num_nodes=x.size(self.node_dim),
        )
        edge_index3, norm3 = add_self_loops(
            edge_index2,
            -norm2,
            fill_value=1.0,
            num_nodes=x.size(self.node_dim),
        )
        output = x * self.weight[0]
        current_x = x
        for k in range(1, self.K):
            if k == 1:
                current_x = self.propagate(edge_index3, x=x, norm=norm3)
            else:
                for _ in range(2):
                    current_x = self.propagate(edge_index3, x=current_x, norm=norm3)
            output = output + self.weight[k] * current_x
        return output

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class DSAGNN(nn.Module):
    """Author EONet architecture from gzhuDuan/DSAGNN (raw logits output)."""

    def __init__(
        self,
        features: int,
        classes: int,
        Ko: int = 10,
        Ke: int = 10,
        dropout1: float = 0.5,
        dropout2: float = 0.5,
        hidden: int = 128,
        Gamma: float = 0.5,
        Epsilon: float = 0.5,
    ):
        super().__init__()
        self.lin1 = Linear(features, hidden)
        self.lin2 = Linear(hidden, classes)
        self.lin5 = Linear(features * 2, 2)
        self.dropout1 = dropout1
        self.dropout2 = dropout2
        self.even_hop = EvenNetLayer(Ke, Gamma)
        self.odd_hop = OddNetLayer(Ko, Epsilon)
        self.reset_parameters()

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.lin5.reset_parameters()
        self.even_hop.reset_parameters()
        self.odd_hop.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        row = edge_index[0]
        deg = degree(row, x.size(0), dtype=x.dtype)
        beta = torch.log(deg + 1.0).view(-1, 1)

        He = self.even_hop(x, edge_index) * beta
        Ho = self.odd_hop(x, edge_index) * beta

        alpha_probs = torch.sigmoid(self.lin5(torch.cat([He, Ho], dim=-1)))
        H = alpha_probs[:, 0:1] * He + alpha_probs[:, 1:2] * Ho

        H = F.dropout(H, p=self.dropout1, training=self.training)
        H = F.relu(self.lin1(H))
        H = F.dropout(H, p=self.dropout2, training=self.training)
        return self.lin2(H)


def sync_cuda(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def profile_training(model_fn, forward_fn, y, tr_m, lr, wd, device: str, warmup: int = 10, steps: int = 100):
    """Return (ms_per_epoch, peak_gpu_mb)."""
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = model_fn()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.train()

    for _ in range(warmup):
        opt.zero_grad()
        out = forward_fn(model)
        loss = F.cross_entropy(out[tr_m], y[tr_m])
        loss.backward()
        opt.step()

    sync_cuda(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        out = forward_fn(model)
        loss = F.cross_entropy(out[tr_m], y[tr_m])
        loss.backward()
        opt.step()
    sync_cuda(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / steps
    peak_mb = torch.cuda.max_memory_allocated() / 1e6 if device.startswith("cuda") else 0.0

    del model, opt
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return elapsed_ms, peak_mb


def run_comparison(device: str):
    out_csv = "results/v9_dsagnn_comparison.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    datasets = ["roman-empire", "minesweeper"]
    tune_grid = [
        {"Ko": 10, "Ke": 10, "Gamma": 0.5, "Epsilon": 0.5, "dropout": 0.3, "lr": 0.01},
        {"Ko": 11, "Ke": 15, "Gamma": 0.6, "Epsilon": 0.1, "dropout": 0.3, "lr": 0.01},
        {"Ko": 16, "Ke": 11, "Gamma": 0.6, "Epsilon": 0.1, "dropout": 0.5, "lr": 0.005},
        {"Ko": 10, "Ke": 2,  "Gamma": 0.3, "Epsilon": 0.2, "dropout": 0.3, "lr": 0.01},
        {"Ko": 11, "Ke": 15, "Gamma": 0.9, "Epsilon": 0.7, "dropout": 0.3, "lr": 0.005},
    ]

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=10, seed=42)
        ei_clean, _ = remove_self_loops(data.edge_index)
        x = data.x.to(device)
        y = data.y.to(device)
        ei = ei_clean.to(device)
        num_nodes = data.num_nodes

        print(f"\n==================== {ds} (N={num_nodes}, F={in_dim}, C={out_dim}) ====================")

        # 1. ParityGNN (Full)
        sync_cuda(device)
        t_pre0 = time.perf_counter()
        odd_op, even_op, _ = compute_parity_rwr_topm(
            data.edge_index, num_nodes, alpha=hp["alpha"],
            num_iters=10, top_m=32, zero_diag=True, device=device,
        )
        set_seed(42)
        h_warm0 = get_warmup_features(data.x, data.y, splits[0][0], device=device)
        pur_op0 = compute_soft_purified_rwr_topm(
            data.edge_index, h_warm0, num_nodes, alpha=hp["alpha"],
            temp=hp["temp"], num_iters=10, top_m=32, zero_diag=True, device=device,
        )
        sync_cuda(device)
        pgnn_pre_s = time.perf_counter() - t_pre0

        pur_ops = [pur_op0]
        for s in range(1, len(splits)):
            set_seed(42 + s)
            h_warm = get_warmup_features(data.x, data.y, splits[s][0], device=device)
            pur_op = compute_soft_purified_rwr_topm(
                data.edge_index, h_warm, num_nodes, alpha=hp["alpha"],
                temp=hp["temp"], num_iters=10, top_m=32, zero_diag=True, device=device,
            )
            pur_ops.append(pur_op)

        pgnn_scores = []
        pgnn_params = 0
        for s, (tr_m, va_m, te_m) in enumerate(splits):
            set_seed(42 + s)
            ops = [odd_op, even_op, pur_ops[s]]
            m = ParityGNN(
                in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]
            ).to(device)
            pgnn_params = count_params(m)
            sc, _ = train_and_eval(
                m,
                lambda: m(x, ops),
                y,
                tr_m.to(device),
                va_m.to(device),
                te_m.to(device),
                lr=hp["lr"],
                wd=hp["wd"],
                epochs=300,
                is_binary=is_bin,
            )
            pgnn_scores.append(float(sc))

        pgnn_ms, pgnn_mb = profile_training(
            lambda: ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]).to(device),
            lambda m: m(x, [odd_op, even_op, pur_ops[0]]),
            y,
            splits[0][0].to(device),
            lr=hp["lr"],
            wd=hp["wd"],
            device=device,
        )
        pgnn_train_s = pgnn_ms * 300.0 / 1000.0
        rows.append({
            "dataset": ds,
            "model": "ParityGNN (Full, Cached)",
            "config": f"K=10,a={hp['alpha']},M=32,h={hp['hidden']}",
            "mean": round(float(np.mean(pgnn_scores)), 4),
            "std": round(float(np.std(pgnn_scores)), 4),
            "params": pgnn_params,
            "precomp_s": round(pgnn_pre_s, 4),
            "ms_per_epoch": round(pgnn_ms, 3),
            "train_300ep_s": round(pgnn_train_s, 3),
            "cold_total_s": round(pgnn_pre_s + pgnn_train_s, 3),
            "peak_gpu_mb": round(pgnn_mb, 2),
            "splits": ";".join(f"{v:.4f}" for v in pgnn_scores),
        })
        print(
            f"[ParityGNN Full]   {np.mean(pgnn_scores):.2f} ± {np.std(pgnn_scores):.2f}% | "
            f"pre={pgnn_pre_s:.2f}s | {pgnn_ms:.2f} ms/ep | 300ep={pgnn_train_s:.2f}s | peak={pgnn_mb:.1f} MB"
        )

        del odd_op, even_op, pur_ops, pur_op0, h_warm0
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        # 2. DSA-GNN (Matched K=10)
        dsa_def_scores = []
        dsa_params = 0
        for s, (tr_m, va_m, te_m) in enumerate(splits):
            set_seed(42 + s)
            m = DSAGNN(
                in_dim, out_dim,
                Ko=10, Ke=10,
                dropout1=hp["dropout"], dropout2=hp["dropout"],
                hidden=hp["hidden"],
                Gamma=hp["alpha"], Epsilon=hp["alpha"],
            ).to(device)
            dsa_params = count_params(m)
            sc, _ = train_and_eval(
                m,
                lambda: m(x, ei),
                y,
                tr_m.to(device),
                va_m.to(device),
                te_m.to(device),
                lr=hp["lr"],
                wd=hp["wd"],
                epochs=300,
                is_binary=is_bin,
            )
            dsa_def_scores.append(float(sc))

        dsa_def_ms, dsa_def_mb = profile_training(
            lambda: DSAGNN(
                in_dim, out_dim, Ko=10, Ke=10,
                dropout1=hp["dropout"], dropout2=hp["dropout"],
                hidden=hp["hidden"], Gamma=hp["alpha"], Epsilon=hp["alpha"],
            ).to(device),
            lambda m: m(x, ei),
            y,
            splits[0][0].to(device),
            lr=hp["lr"],
            wd=hp["wd"],
            device=device,
        )
        dsa_def_train_s = dsa_def_ms * 300.0 / 1000.0
        rows.append({
            "dataset": ds,
            "model": "DSA-GNN (Matched K=10)",
            "config": f"Ko=10,Ke=10,G={hp['alpha']},E={hp['alpha']},h={hp['hidden']}",
            "mean": round(float(np.mean(dsa_def_scores)), 4),
            "std": round(float(np.std(dsa_def_scores)), 4),
            "params": dsa_params,
            "precomp_s": 0.0,
            "ms_per_epoch": round(dsa_def_ms, 3),
            "train_300ep_s": round(dsa_def_train_s, 3),
            "cold_total_s": round(dsa_def_train_s, 3),
            "peak_gpu_mb": round(dsa_def_mb, 2),
            "splits": ";".join(f"{v:.4f}" for v in dsa_def_scores),
        })
        print(
            f"[DSA-GNN Matched]  {np.mean(dsa_def_scores):.2f} ± {np.std(dsa_def_scores):.2f}% | "
            f"pre=0.00s | {dsa_def_ms:.2f} ms/ep | 300ep={dsa_def_train_s:.2f}s | peak={dsa_def_mb:.1f} MB"
        )

        # 3. DSA-GNN (Val-Tuned on Split 0)
        tr0, va0, _ = splits[0]
        best_cfg, best_val = None, -1.0
        for cfg in tune_grid:
            set_seed(42)
            m = DSAGNN(
                in_dim, out_dim,
                Ko=cfg["Ko"], Ke=cfg["Ke"],
                dropout1=cfg["dropout"], dropout2=cfg["dropout"],
                hidden=hp["hidden"],
                Gamma=cfg["Gamma"], Epsilon=cfg["Epsilon"],
            ).to(device)
            val_sc, _ = train_and_eval(
                m,
                lambda: m(x, ei),
                y,
                tr0.to(device),
                va0.to(device),
                va0.to(device),
                lr=cfg["lr"],
                wd=hp["wd"],
                epochs=300,
                is_binary=is_bin,
            )
            if float(val_sc) > best_val:
                best_val = float(val_sc)
                best_cfg = cfg

        dsa_tuned_scores = []
        dsa_tuned_params = 0
        for s, (tr_m, va_m, te_m) in enumerate(splits):
            set_seed(42 + s)
            m = DSAGNN(
                in_dim, out_dim,
                Ko=best_cfg["Ko"], Ke=best_cfg["Ke"],
                dropout1=best_cfg["dropout"], dropout2=best_cfg["dropout"],
                hidden=hp["hidden"],
                Gamma=best_cfg["Gamma"], Epsilon=best_cfg["Epsilon"],
            ).to(device)
            dsa_tuned_params = count_params(m)
            sc, _ = train_and_eval(
                m,
                lambda: m(x, ei),
                y,
                tr_m.to(device),
                va_m.to(device),
                te_m.to(device),
                lr=best_cfg["lr"],
                wd=hp["wd"],
                epochs=300,
                is_binary=is_bin,
            )
            dsa_tuned_scores.append(float(sc))

        dsa_t_ms, dsa_t_mb = profile_training(
            lambda: DSAGNN(
                in_dim, out_dim,
                Ko=best_cfg["Ko"], Ke=best_cfg["Ke"],
                dropout1=best_cfg["dropout"], dropout2=best_cfg["dropout"],
                hidden=hp["hidden"],
                Gamma=best_cfg["Gamma"], Epsilon=best_cfg["Epsilon"],
            ).to(device),
            lambda m: m(x, ei),
            y,
            splits[0][0].to(device),
            lr=best_cfg["lr"],
            wd=hp["wd"],
            device=device,
        )
        dsa_t_train_s = dsa_t_ms * 300.0 / 1000.0
        cfg_str = (
            f"Ko={best_cfg['Ko']},Ke={best_cfg['Ke']},"
            f"G={best_cfg['Gamma']},E={best_cfg['Epsilon']},"
            f"do={best_cfg['dropout']},lr={best_cfg['lr']}"
        )
        rows.append({
            "dataset": ds,
            "model": "DSA-GNN (Val-Tuned)",
            "config": cfg_str,
            "mean": round(float(np.mean(dsa_tuned_scores)), 4),
            "std": round(float(np.std(dsa_tuned_scores)), 4),
            "params": dsa_tuned_params,
            "precomp_s": 0.0,
            "ms_per_epoch": round(dsa_t_ms, 3),
            "train_300ep_s": round(dsa_t_train_s, 3),
            "cold_total_s": round(dsa_t_train_s, 3),
            "peak_gpu_mb": round(dsa_t_mb, 2),
            "splits": ";".join(f"{v:.4f}" for v in dsa_tuned_scores),
        })
        print(
            f"[DSA-GNN Tuned]    {np.mean(dsa_tuned_scores):.2f} ± {np.std(dsa_tuned_scores):.2f}% ({cfg_str}) | "
            f"pre=0.00s | {dsa_t_ms:.2f} ms/ep | 300ep={dsa_t_train_s:.2f}s | peak={dsa_t_mb:.1f} MB"
        )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_comparison(device)
