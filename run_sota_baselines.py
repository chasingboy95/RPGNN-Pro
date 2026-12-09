import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.utils import (
    add_self_loops,
    degree,
    remove_self_loops,
    to_undirected,
)

from src.data import get_dataset, get_splits

torch.sparse.check_sparse_tensor_invariants.disable()

ALL_DATASETS = [
    "roman-empire",
    "amazon-ratings",
    "minesweeper",
    "tolokers",
    "texas",
    "cornell",
    "wisconsin",
    "actor",
    "cora",
    "citeseer",
    "pubmed",
]
MODERN_HETERO = {"roman-empire", "amazon-ratings", "minesweeper", "tolokers"}
BINARY_DATASETS = {"minesweeper", "tolokers"}
ALL_MODELS = ["FSGNN", "ACM-GCN", "GloGNN"]


def get_hparams(dataset: str):
    """与 ParityGNN v2 / H2GCN-Lite 保持严格一致的容量与优化超参协议。"""
    if dataset.lower() in MODERN_HETERO:
        return dict(hidden=128, dropout=0.3, lr=0.005, wd=5e-4)
    return dict(hidden=64, dropout=0.6, lr=0.01, wd=5e-4)


@torch.no_grad()
def eval_metric(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_binary: bool
) -> float:
    scores, labels = logits[mask], y[mask]
    if is_binary:
        probs = scores.softmax(dim=-1)[:, 1].cpu().numpy()
        return float(roc_auc_score(labels.cpu().numpy(), probs))
    return float((scores.argmax(dim=-1) == labels).float().mean().item())


def build_sym_adj(
    edge_index: torch.Tensor, num_nodes: int, add_loops: bool, device: str
) -> torch.Tensor:
    """构建对称归一化稀疏邻接矩阵 D^{-1/2} A D^{-1/2}。"""
    ei = to_undirected(edge_index, num_nodes=num_nodes).to(device)
    if add_loops:
        ei, _ = add_self_loops(ei, num_nodes=num_nodes)
    else:
        ei, _ = remove_self_loops(ei)

    if ei.size(1) == 0:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            (num_nodes, num_nodes),
            device=device,
        ).coalesce()

    row, col = ei[0], ei[1]
    deg = degree(row, num_nodes=num_nodes).clamp(min=1.0)
    deg_inv_sqrt = deg.pow(-0.5)
    val = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=device
    ).coalesce()


# =============================================================================
# 1. FSGNN (Maurya et al., 2022)
# =============================================================================
@torch.no_grad()
def precompute_fsgnn_views(
    x: torch.Tensor,
    adj_no_loop: torch.Tensor,
    adj_loop: torch.Tensor,
    num_hops: int = 3,
):
    views = [x]
    h_no = x
    for _ in range(num_hops):
        h_no = torch.sparse.mm(adj_no_loop, h_no)
        views.append(h_no)
    h_loop = x
    for _ in range(num_hops):
        h_loop = torch.sparse.mm(adj_loop, h_loop)
        views.append(h_loop)
    return views


class FSGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_views: int,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.dropout = dropout
        self.num_views = num_views
        self.projs = nn.ModuleList(
            [nn.Linear(in_dim, hidden_dim) for _ in range(num_views)]
        )
        self.att = nn.Parameter(torch.ones(num_views))
        self.classifier = nn.Linear(hidden_dim * num_views, out_dim)

    def forward(self, views: list):
        weights = F.softmax(self.att, dim=0)
        reps = []
        for i, (v, proj) in enumerate(zip(views, self.projs)):
            h = F.dropout(v, p=self.dropout, training=self.training)
            h = F.relu(proj(h))
            h = F.normalize(h, p=2, dim=-1, eps=1e-8)
            reps.append(weights[i] * h)
        z = F.dropout(torch.cat(reps, dim=-1), p=self.dropout, training=self.training)
        return self.classifier(z)


# =============================================================================
# 2. ACM-GCN (Luan et al., NeurIPS 2022)
# =============================================================================
class ACMGraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc_low = nn.Linear(in_dim, out_dim)
        self.fc_high = nn.Linear(in_dim, out_dim)
        self.fc_id = nn.Linear(in_dim, out_dim)

        self.att_low = nn.Linear(out_dim, 1)
        self.att_high = nn.Linear(out_dim, 1)
        self.att_id = nn.Linear(out_dim, 1)
        self.att_mix = nn.Linear(3, 3)

    def forward(self, x: torch.Tensor, adj_low: torch.Tensor):
        h_low = F.relu(torch.sparse.mm(adj_low, self.fc_low(x)))
        x_hp = self.fc_high(x)
        h_high = F.relu(x_hp - torch.sparse.mm(adj_low, x_hp))
        h_id = F.relu(self.fc_id(x))

        a_low = torch.sigmoid(self.att_low(h_low))
        a_high = torch.sigmoid(self.att_high(h_high))
        a_id = torch.sigmoid(self.att_id(h_id))
        alpha = F.softmax(
            self.att_mix(torch.cat([a_low, a_high, a_id], dim=-1)), dim=-1
        )
        return alpha[:, 0:1] * h_low + alpha[:, 1:2] * h_high + alpha[:, 2:3] * h_id


class ACMGCN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.dropout = dropout
        self.conv1 = ACMGraphConv(in_dim, hidden_dim)
        self.conv2 = ACMGraphConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_low: torch.Tensor):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.conv1(h, adj_low)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, adj_low)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


# =============================================================================
# 3. GloGNN (Li et al., ICML 2022) — Exact Woodbury Scalable Solver O(N d^2)
# =============================================================================
class GloGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_nodes: int,
        dropout: float = 0.5,
        alpha: float = 0.5,
        beta: float = 1.0,
        gamma: float = 1.0,
        orders: int = 2,
    ):
        super().__init__()
        self.dropout = dropout
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.orders = orders

        self.fc_x = nn.Linear(in_dim, hidden_dim)
        self.W_a = nn.Parameter(torch.empty(num_nodes, hidden_dim))
        nn.init.xavier_uniform_(self.W_a)

        self.orders_weight = nn.Parameter(torch.ones(orders))
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_loop: torch.Tensor):
        h_x = F.relu(self.fc_x(F.dropout(x, p=self.dropout, training=self.training)))
        h_a = F.relu(torch.sparse.mm(adj_loop, self.W_a))
        h_a = F.dropout(h_a, p=self.dropout, training=self.training)
        h0 = (1.0 - self.alpha) * h_x + self.alpha * h_a

        # Woodbury 恒等式精确计算 Z H0 = (H H^T + beta B)(H H^T + lam I)^{-1} H
        h_norm = F.normalize(h0, p=2, dim=-1, eps=1e-8)
        d = h_norm.size(1)
        lam = self.gamma + self.beta
        eye_d = torch.eye(d, device=x.device, dtype=h_norm.dtype)
        gram = h_norm.t() @ h_norm + lam * eye_d
        M = torch.linalg.solve(gram, h_norm.t()).t()  # [N, d]

        global_term = h_norm @ (h_norm.t() @ M)
        delta = F.softmax(self.orders_weight, dim=0)
        local_term = torch.zeros_like(M)
        curr = M
        for k in range(self.orders):
            curr = torch.sparse.mm(adj_loop, curr)
            local_term = local_term + delta[k] * curr

        h_prop = global_term + self.beta * local_term
        h_out = self.norm((1.0 - self.alpha) * h0 + self.alpha * h_prop)
        h_out = F.dropout(F.relu(h_out), p=self.dropout, training=self.training)
        return self.classifier(h_out)


def evaluate_model(
    dataset: str,
    model_name: str,
    epochs: int,
    num_splits: int,
    seed: int,
    device: str,
):
    ds = dataset.lower()
    hp = get_hparams(ds)
    is_binary = ds in BINARY_DATASETS

    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=num_splits, seed=seed)
    x, y = data.x.to(device), data.y.to(device)

    adj_loop = build_sym_adj(
        data.edge_index, data.num_nodes, add_loops=True, device=device
    )
    adj_no_loop = (
        build_sym_adj(data.edge_index, data.num_nodes, add_loops=False, device=device)
        if model_name == "FSGNN"
        else None
    )
    fsgnn_views = (
        precompute_fsgnn_views(x, adj_no_loop, adj_loop, num_hops=3)
        if model_name == "FSGNN"
        else None
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    scores, train_times = [], []
    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        torch.manual_seed(seed + split_id)
        tr_mask = tr_mask.to(device)
        va_mask = va_mask.to(device)
        te_mask = te_mask.to(device)

        if model_name == "FSGNN":
            model = FSGNN(
                in_dim,
                hp["hidden"],
                out_dim,
                num_views=len(fsgnn_views),
                dropout=hp["dropout"],
            ).to(device)
        elif model_name == "ACM-GCN":
            model = ACMGCN(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]).to(
                device
            )
        elif model_name == "GloGNN":
            model = GloGNN(
                in_dim,
                hp["hidden"],
                out_dim,
                num_nodes=data.num_nodes,
                dropout=hp["dropout"],
            ).to(device)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        optimizer = torch.optim.Adam(
            model.parameters(), lr=hp["lr"], weight_decay=hp["wd"]
        )
        best_val_score, best_val_loss, best_logits = -1.0, float("inf"), None

        t0 = time.time()
        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            out = model(fsgnn_views) if model_name == "FSGNN" else model(x, adj_loop)
            loss = F.cross_entropy(out[tr_mask], y[tr_mask])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                logits = (
                    model(fsgnn_views) if model_name == "FSGNN" else model(x, adj_loop)
                )
                val_loss = F.cross_entropy(logits[va_mask], y[va_mask]).item()
                val_score = eval_metric(logits, y, va_mask, is_binary)
                if (val_score, -val_loss) > (best_val_score, -best_val_loss):
                    best_val_score, best_val_loss, best_logits = (
                        val_score,
                        val_loss,
                        logits,
                    )

        train_times.append(time.time() - t0)
        scores.append(eval_metric(best_logits, y, te_mask, is_binary) * 100.0)

    peak_mem = (
        torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    )
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "dataset": ds,
        "model": model_name,
        "metric": "ROC-AUC" if is_binary else "Acc",
        "mean": round(float(np.mean(scores)), 4),
        "std": round(float(np.std(scores)), 4),
        "avg_train_s": round(float(np.mean(train_times)), 2),
        "peak_mem_mb": round(float(peak_mem), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_csv", type=str, default="results/sota_baselines.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    file_exists = os.path.exists(args.save_csv)
    fieldnames = [
        "dataset",
        "model",
        "metric",
        "mean",
        "std",
        "avg_train_s",
        "peak_mem_mb",
    ]

    for ds in args.datasets:
        print(f"\n========== {ds.upper()} ==========")
        for m in args.models:
            row = evaluate_model(ds, m, args.epochs, args.num_splits, args.seed, device)
            print(
                f"{m:<10} | {row['metric']:<7} {row['mean']:6.2f} ± {row['std']:4.2f}% "
                f"| Train: {row['avg_train_s']:5.2f}s | Mem: {row['peak_mem_mb']:6.1f} MB"
            )
            with open(args.save_csv, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                    file_exists = True
                writer.writerow(row)

    print(f"\nAll baseline results saved to {args.save_csv}")


if __name__ == "__main__":
    main()
