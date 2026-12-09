"""Unified runner for all 10 GNN baselines under the ParityGNN evaluation protocol."""

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.baselines import (
    ALL_BASELINES,
    ACMGCN,
    FAGCN,
    FSGNN,
    GAT,
    GCN,
    GloGNN,
    GNNGuard,
    GPRGNN,
    H2GCNLite,
    MLP,
    precompute_fsgnn_views,
)
from src.config import ALL_DATASETS, get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import get_peak_mem_mb, reset_mem_stats, set_seed, train_and_eval
from src.graph_ops import build_sym_norm_adj


def build_baseline_and_forward(
    model_name: str,
    in_dim: int,
    out_dim: int,
    num_nodes: int,
    hp: dict,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    adj_loop: torch.Tensor,
    adj_no_loop: torch.Tensor,
    fsgnn_views: list,
    device: str,
):
    h, d = hp["hidden"], hp["dropout"]
    if model_name == "MLP":
        model = MLP(in_dim, h, out_dim, dropout=d).to(device)
        return model, lambda: model(x)
    if model_name == "GCN":
        model = GCN(in_dim, h, out_dim, dropout=d).to(device)
        return model, lambda: model(x, edge_index)
    if model_name == "GAT":
        model = GAT(in_dim, h, out_dim, dropout=d).to(device)
        return model, lambda: model(x, edge_index)
    if model_name == "FAGCN":
        model = FAGCN(in_dim, h, out_dim, dropout=d).to(device)
        return model, lambda: model(x, edge_index)
    if model_name == "GPR-GNN":
        model = GPRGNN(in_dim, h, out_dim, dropout=d).to(device)
        return model, lambda: model(x, adj_loop)
    if model_name == "H2GCN-Lite":
        model = H2GCNLite(in_dim, h, out_dim, dropout=d).to(device)
        return model, lambda: model(x, adj_no_loop)
    if model_name == "FSGNN":
        model = FSGNN(in_dim, h, out_dim, num_views=len(fsgnn_views), dropout=d).to(device)
        return model, lambda: model(fsgnn_views)
    if model_name == "ACM-GCN":
        model = ACMGCN(in_dim, h, out_dim, dropout=d).to(device)
        return model, lambda: model(x, adj_loop)
    if model_name == "GloGNN":
        model = GloGNN(in_dim, h, out_dim, num_nodes=num_nodes, dropout=d).to(device)
        return model, lambda: model(x, adj_loop)
    if model_name == "GNNGuard":
        model = GNNGuard(in_dim, h, out_dim, dropout=d, p0=0.1).to(device)
        return model, lambda: model(x, edge_index)
    raise ValueError(f"Unknown baseline: {model_name}")


def evaluate_baseline(
    dataset: str,
    model_name: str,
    args,
    device: str,
) -> dict:
    ds = dataset.lower()
    hp = get_hparams(ds)
    for key in ("hidden", "dropout", "lr", "wd"):
        override = getattr(args, key)
        if override is not None:
            hp[key] = override

    is_binary = is_binary_dataset(ds)
    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)

    x, y = data.x.to(device), data.y.to(device)
    edge_index = data.edge_index.to(device)
    adj_loop = (
        build_sym_norm_adj(edge_index, data.num_nodes, add_loops=True, device=device)
        if model_name in {"GPR-GNN", "FSGNN", "ACM-GCN", "GloGNN"}
        else None
    )
    adj_no_loop = (
        build_sym_norm_adj(edge_index, data.num_nodes, add_loops=False, device=device)
        if model_name in {"H2GCN-Lite", "FSGNN"}
        else None
    )
    fsgnn_views = (
        precompute_fsgnn_views(x, adj_no_loop, adj_loop, num_hops=3)
        if model_name == "FSGNN"
        else None
    )

    reset_mem_stats(device)
    scores, train_times = [], []

    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        set_seed(args.seed + split_id)
        tr_m, va_m, te_m = tr_mask.to(device), va_mask.to(device), te_mask.to(device)
        model, fwd = build_baseline_and_forward(
            model_name,
            in_dim,
            out_dim,
            data.num_nodes,
            hp,
            x,
            edge_index,
            adj_loop,
            adj_no_loop,
            fsgnn_views,
            device,
        )
        score, train_s = train_and_eval(
            model,
            fwd,
            y,
            tr_m,
            va_m,
            te_m,
            lr=hp["lr"],
            wd=hp["wd"],
            epochs=args.epochs,
            is_binary=is_binary,
        )
        scores.append(score)
        train_times.append(train_s)

    peak_mem = get_peak_mem_mb(device)
    return {
        "dataset": ds,
        "model": model_name,
        "metric": "ROC-AUC" if is_binary else "Acc",
        "mean": round(float(np.mean(scores)), 4),
        "std": round(float(np.std(scores)), 4),
        "avg_train_s": round(float(np.mean(train_times)), 2),
        "peak_mem_mb": round(float(peak_mem), 1),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", default=list(ALL_DATASETS), choices=(*ALL_DATASETS, "all")
    )
    parser.add_argument(
        "--models", nargs="+", default=list(ALL_BASELINES), choices=ALL_BASELINES
    )
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--wd", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_csv", type=str, default="results/all_baselines.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = ALL_DATASETS if "all" in args.datasets else args.datasets

    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    file_exists = os.path.exists(args.save_csv) and os.path.getsize(args.save_csv) > 0
    fieldnames = [
        "dataset",
        "model",
        "metric",
        "mean",
        "std",
        "avg_train_s",
        "peak_mem_mb",
    ]

    for ds in dict.fromkeys(datasets):
        print(f"\n========== {ds.upper()} ==========")
        for m in dict.fromkeys(args.models):
            row = evaluate_baseline(ds, m, args, device)
            print(
                f"{m:<11} | {row['metric']:<7} {row['mean']:6.2f} ± {row['std']:4.2f}% "
                f"| Train: {row['avg_train_s']:5.2f}s | Mem: {row['peak_mem_mb']:6.1f} MB"
            )
            with open(args.save_csv, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                    file_exists = True
                writer.writerow(row)

    print(f"\nSaved baseline results to {args.save_csv}")


if __name__ == "__main__":
    main()
