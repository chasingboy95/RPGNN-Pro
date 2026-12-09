"""Compare edge-budget-matched pruning and zeroing only the original RWR view."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.utils import to_undirected

from legacy.run_noise_robustness import inject_random_noise_edges
from src.data import get_dataset, get_splits
from legacy.model_v1 import ParityGNN
from legacy.pruning_rwr import (
    compute_sparse_rwr_topm,
    get_warmup_features,
    prune_edges_one_step,
    strip_diagonal_and_rownorm,
)
from legacy.train_v1 import eval_metric


DATASETS = ("cora", "amazon-ratings")
MODES = ("prob", "random_matched", "zero_bridge")


def paired_pruned_operators(edge_index, features, num_nodes, args, random_rng):
    """Match absolute edge counts at every depth of each independent trajectory."""
    accumulated = [[None] * args.K for _ in range(2)]
    budgets = []
    for _ in range(args.S):
        prob_edges = random_edges = edge_index
        trajectory = []
        for depth in range(args.K):
            prob_edges = prune_edges_one_step(prob_edges, features, num_nodes, mode="prob")
            keep = int((prob_edges[0] < prob_edges[1]).sum())
            candidates = random_edges[:, random_edges[0] < random_edges[1]]
            if keep > candidates.size(1):
                raise RuntimeError("Invalid budget for nested random pruning")
            choice = torch.randperm(candidates.size(1), generator=random_rng, device=edge_index.device)
            random_edges = to_undirected(candidates[:, choice[:keep]], num_nodes=num_nodes)
            if random_edges.size(1) != 2 * keep:
                raise RuntimeError("Random pruning missed the prescribed edge budget")
            trajectory.append(keep)
            for branch, edges in enumerate((prob_edges, random_edges)):
                op = rwr(edges, num_nodes, args)
                previous = accumulated[branch][depth]
                accumulated[branch][depth] = op if previous is None else (previous + op).coalesce()
        budgets.append(trajectory)
    operators = [
        [strip_diagonal_and_rownorm(op / args.S) for op in branch]
        for branch in accumulated
    ]
    return operators, budgets


def rwr(edges, nodes, args):
    return compute_sparse_rwr_topm(
        edges, nodes, alpha=args.alpha, top_m=args.top_m, device=str(edges.device),
    )


def zero_operator(op):
    """Keep the bridge slot and all classifier parameters while zeroing its signal."""
    return torch.sparse_coo_tensor(
        op.indices()[:, :0], op.values()[:0], op.shape, is_coalesced=True,
    )


def train_variant(x, y, masks, classes, operators, args, seed):
    torch.manual_seed(seed)
    model = ParityGNN(x.size(1), args.hidden, classes, len(operators), args.dropout, "tri_channel").to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    tr, va, te = masks
    best_key, best_logits = (-float("inf"), -float("inf")), None
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x, operators)
        F.cross_entropy(logits[tr], y[tr]).backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x, operators)
            val_loss = F.cross_entropy(logits[va], y[va]).item()
            key = (eval_metric(logits, y, va, False), -val_loss)
            if key > best_key:
                best_key, best_logits = key, logits
    score = 100 * eval_metric(best_logits, y, te, False)
    return score, time.perf_counter() - start


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--noise_ratios", type=float, nargs="+", default=[0.0, 0.4])
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--S", type=int, default=5)
    parser.add_argument("--top_m", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--split_indices", nargs="+", type=int, help="Zero-based split indices")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_csv", type=Path, default=Path("results/paired_ablation.csv"))
    args = parser.parse_args()
    if min(args.K, args.S, args.top_m, args.epochs, args.num_splits) < 1:
        parser.error("K, S, top_m, epochs and num_splits must be positive")
    if not 0 < args.alpha <= 1 or any(not 0 <= r <= 1 for r in args.noise_ratios):
        parser.error("alpha must be in (0,1] and noise ratios in [0,1]")
    if args.split_indices is None:
        args.split_indices = list(range(args.num_splits))
    if len(set(args.split_indices)) != len(args.split_indices) or any(
        not 0 <= index < args.num_splits for index in args.split_indices
    ):
        parser.error("split indices must be distinct and within num_splits")
    return args


def run_dataset(dataset, args, device):
    data, _, classes = get_dataset(dataset)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    x, y = data.x.to(device), data.y.to(device)
    for noise in dict.fromkeys(args.noise_ratios):
        noise_seed = args.seed + round(noise * 1000)
        edges = inject_random_noise_edges(data.edge_index, data.num_nodes, noise, noise_seed).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        original = strip_diagonal_and_rownorm(rwr(edges, data.num_nodes, args))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        original_time = time.perf_counter() - start
        zero_bridge = zero_operator(original)
        for split_id in args.split_indices:
            seed = args.seed + split_id
            torch.manual_seed(seed)
            masks = [mask.to(device) for mask in splits[split_id]]
            start = time.perf_counter()
            features = get_warmup_features(x, y, masks[0], device=str(device))
            random_rng = torch.Generator(device=device).manual_seed(seed + 10000)
            (prob, random), budgets = paired_pruned_operators(
                edges, features, data.num_nodes, args, random_rng,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            paired_preproc_s = time.perf_counter() - start
            variants = ([original, *prob], [original, *random], [zero_bridge, *prob])
            row = {
                "dataset": dataset, "noise_ratio": noise, "split": split_id,
                "seed": seed, "noise_seed": noise_seed, "K": args.K, "S": args.S,
                "alpha": args.alpha, "top_m": args.top_m, "epochs": args.epochs,
                "hidden": args.hidden, "dropout": args.dropout, "lr": args.lr, "wd": args.wd,
                "original_preproc_s": original_time, "paired_preproc_s": paired_preproc_s,
                "edge_budgets": ";".join(":".join(map(str, counts)) for counts in budgets),
            }
            for variant, operators in zip(MODES, variants, strict=True):
                score, seconds = train_variant(x, y, masks, classes, operators, args, seed)
                row[variant], row[f"{variant}_train_s"] = score, seconds
            yield row


def main():
    args = parse_args()
    device = torch.device(args.device)
    args.save_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.save_csv.open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for dataset in dict.fromkeys(args.datasets):
            rows = []
            for row in run_dataset(dataset, args, device):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(
                    f"{dataset} noise={row['noise_ratio']:.2f} split={row['split'] + 1}: "
                    + ", ".join(f"{v}={row[v]:.2f}" for v in MODES),
                    flush=True,
                )
            for noise in dict.fromkeys(args.noise_ratios):
                subset = [row for row in rows if row["noise_ratio"] == noise]
                full, random, zero = (np.array([row[v] for row in subset]) for v in MODES)
                print(
                    f"{dataset} noise={noise:.2f} n={len(subset)} "
                    f"Prob-Random={np.mean(full-random):+.3f} pp, "
                    f"Full-ZeroBridge={np.mean(full-zero):+.3f} pp",
                    flush=True,
                )


if __name__ == "__main__":
    main()
