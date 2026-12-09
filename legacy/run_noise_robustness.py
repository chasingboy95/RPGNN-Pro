import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import remove_self_loops

from src.data import get_dataset, get_splits
from legacy.model_v1 import ParityGNN
from legacy.pruning_rwr import get_or_build_operators, strip_diagonal_and_rownorm

BINARY_DATASETS = {"minesweeper", "tolokers"}


def build_norm_adj(
    edge_index: torch.Tensor, num_nodes: int, add_self_loops: bool = False
):
    ei = edge_index
    if not add_self_loops:
        ei, _ = remove_self_loops(ei)
    ei_norm, ew_norm = gcn_norm(
        ei, num_nodes=num_nodes, add_self_loops=add_self_loops, dtype=torch.float32
    )
    return torch.sparse_coo_tensor(ei_norm, ew_norm, (num_nodes, num_nodes)).coalesce()


class H2GCNLite(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.dropout = dropout
        self.emb = nn.Linear(in_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim * 3, out_dim)

    def forward(self, x: torch.Tensor, adj_noloop: torch.Tensor):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h0 = F.relu(self.emb(x))
        h1 = torch.sparse.mm(adj_noloop, h0)
        h2 = torch.sparse.mm(adj_noloop, h1)
        z = torch.cat([h0, h1, h2], dim=-1)
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.classifier(z)


def inject_random_noise_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    noise_ratio: float,
    seed: int = 42,
) -> torch.Tensor:
    if noise_ratio <= 0.0 or num_nodes < 2:
        return edge_index

    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    ei_cpu = edge_index.detach().cpu()
    existing = set()
    num_existing_undirected = 0
    u_list, v_list = ei_cpu[0].tolist(), ei_cpu[1].tolist()
    for u, v in zip(u_list, v_list):
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) not in existing:
            existing.add((a, b))
            num_existing_undirected += 1

    target_new = int(round(num_existing_undirected * noise_ratio))
    if target_new <= 0:
        return edge_index

    added_pairs = []
    added_set = set()
    batch_size = max(target_new * 4 + 64, 4096)

    while len(added_pairs) < target_new:
        src = torch.randint(0, num_nodes, (batch_size,), generator=rng)
        dst = torch.randint(0, num_nodes, (batch_size,), generator=rng)
        for s, d in zip(src.tolist(), dst.tolist()):
            if s == d:
                continue
            a, b = (s, d) if s < d else (d, s)
            pair = (a, b)
            if pair not in existing and pair not in added_set:
                added_set.add(pair)
                added_pairs.append(pair)
                if len(added_pairs) >= target_new:
                    break

    new_u = [p[0] for p in added_pairs] + [p[1] for p in added_pairs]
    new_v = [p[1] for p in added_pairs] + [p[0] for p in added_pairs]
    noise_ei = torch.tensor([new_u, new_v], dtype=edge_index.dtype)
    return torch.cat([ei_cpu, noise_ei], dim=1)


@torch.no_grad()
def eval_metric(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_binary: bool
) -> float:
    scores, labels = logits[mask], y[mask]
    if is_binary:
        probs = scores.softmax(dim=-1)[:, 1].cpu().numpy()
        return float(roc_auc_score(labels.cpu().numpy(), probs))
    pred = scores.argmax(dim=-1)
    return float((pred == labels).float().mean().item())


def eval_h2gcn_on_noisy_graph(
    dataset_name: str,
    noisy_edge_index: torch.Tensor,
    args,
    device: str,
):
    data, in_dim, out_dim = get_dataset(dataset_name)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    is_binary = dataset_name.lower() in BINARY_DATASETS

    x = data.x.to(device)
    y = data.y.to(device)
    ei = noisy_edge_index.to(device)
    adj_noloop = build_norm_adj(ei, data.num_nodes, add_self_loops=False).to(device)

    scores, elapsed = [], []
    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        torch.manual_seed(args.seed + split_id)
        tr_mask, va_mask, te_mask = (
            tr_mask.to(device),
            va_mask.to(device),
            te_mask.to(device),
        )

        model = H2GCNLite(in_dim, args.hidden, out_dim, dropout=args.dropout).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.wd
        )

        best_val_score, best_val_loss = -1.0, float("inf")
        best_logits = None
        t0 = time.time()

        for _ in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            out = model(x, adj_noloop=adj_noloop)
            loss = F.cross_entropy(out[tr_mask], y[tr_mask])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                logits = model(x, adj_noloop=adj_noloop)
                val_loss = F.cross_entropy(logits[va_mask], y[va_mask]).item()
                val_score = eval_metric(logits, y, va_mask, is_binary)
                if (val_score, -val_loss) > (best_val_score, -best_val_loss):
                    best_val_score, best_val_loss = val_score, val_loss
                    best_logits = logits

        elapsed.append(time.time() - t0)
        scores.append(eval_metric(best_logits, y, te_mask, is_binary) * 100.0)

    return float(np.mean(scores)), float(np.std(scores)), float(np.mean(elapsed))


def eval_paritygnn_on_noisy_graph(
    dataset_name: str,
    noisy_edge_index: torch.Tensor,
    noise_ratio: float,
    args,
    device: str,
):
    data, in_dim, out_dim = get_dataset(dataset_name)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    is_binary = dataset_name.lower() in BINARY_DATASETS

    x = data.x.to(device)
    y = data.y.to(device)
    cache_ds_name = (
        dataset_name.lower()
        if noise_ratio <= 0.0
        else f"{dataset_name.lower()}_noise{int(round(noise_ratio * 100))}"
    )

    scores, elapsed = [], []
    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        torch.manual_seed(args.seed + split_id)
        operators = get_or_build_operators(
            dataset_name=cache_ds_name,
            split_id=split_id,
            edge_index=noisy_edge_index,
            x=data.x,
            y=data.y,
            tr_mask=tr_mask,
            num_nodes=data.num_nodes,
            K=args.K,
            S=args.S,
            alpha=args.alpha,
            top_m=args.top_m,
            prune_mode="prob",
            prune_rule="or",
            cache_dir=args.cache_dir,
            use_cache=True,
            device=device,
            show_progress=False,
        )
        if args.zero_diag:
            operators = [strip_diagonal_and_rownorm(op) for op in operators]

        tr_mask, va_mask, te_mask = (
            tr_mask.to(device),
            va_mask.to(device),
            te_mask.to(device),
        )
        model = ParityGNN(
            in_dim,
            args.hidden,
            out_dim,
            len(operators),
            dropout=args.dropout,
            fusion="tri_channel",
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.wd
        )

        best_val_score, best_val_loss = -1.0, float("inf")
        best_logits = None
        t0 = time.time()

        for _ in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            out = model(x, operators)
            loss = F.cross_entropy(out[tr_mask], y[tr_mask])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                logits = model(x, operators)
                val_loss = F.cross_entropy(logits[va_mask], y[va_mask]).item()
                val_score = eval_metric(logits, y, va_mask, is_binary)
                if (val_score, -val_loss) > (best_val_score, -best_val_loss):
                    best_val_score, best_val_loss = val_score, val_loss
                    best_logits = logits

        elapsed.append(time.time() - t0)
        scores.append(eval_metric(best_logits, y, te_mask, is_binary) * 100.0)

    return float(np.mean(scores)), float(np.std(scores)), float(np.mean(elapsed))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cora", "amazon-ratings"])
    parser.add_argument(
        "--noise_ratios", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.4]
    )
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--S", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--top_m", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zero_diag", action="store_true", default=True)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--save_csv", type=str, default="results/noise_robustness.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)

    rows = []
    for ds in args.datasets:
        data, _, _ = get_dataset(ds)
        is_binary = ds.lower() in BINARY_DATASETS
        metric_name = "ROC-AUC" if is_binary else "Acc"

        print(
            f"\n==================== {ds.upper()} ({metric_name}) ===================="
        )
        for ratio in args.noise_ratios:
            noisy_ei = inject_random_noise_edges(
                data.edge_index,
                num_nodes=data.num_nodes,
                noise_ratio=ratio,
                seed=args.seed + int(round(ratio * 1000)),
            )
            h2_mean, h2_std, h2_t = eval_h2gcn_on_noisy_graph(
                ds, noisy_ei, args, device
            )
            rp_mean, rp_std, rp_t = eval_paritygnn_on_noisy_graph(
                ds, noisy_ei, ratio, args, device
            )
            diff = rp_mean - h2_mean

            row = {
                "dataset": ds,
                "metric": metric_name,
                "noise_ratio": ratio,
                "h2gcn_mean": round(h2_mean, 4),
                "h2gcn_std": round(h2_std, 4),
                "paritygnn_mean": round(rp_mean, 4),
                "paritygnn_std": round(rp_std, 4),
                "paritygnn_minus_h2gcn": round(diff, 4),
                "h2gcn_time_s": round(h2_t, 2),
                "paritygnn_time_s": round(rp_t, 2),
            }
            rows.append(row)
            print(
                f"Noise {ratio * 100:4.0f}% | H2GCN-Lite: {h2_mean:6.2f} ± {h2_std:4.2f}% "
                f"| ParityGNN: {rp_mean:6.2f} ± {rp_std:4.2f}% | Diff: {diff:+6.2f}"
            )

    file_exists = os.path.exists(args.save_csv)
    with open(args.save_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "metric",
                "noise_ratio",
                "h2gcn_mean",
                "h2gcn_std",
                "paritygnn_mean",
                "paritygnn_std",
                "paritygnn_minus_h2gcn",
                "h2gcn_time_s",
                "paritygnn_time_s",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved to {args.save_csv}")


if __name__ == "__main__":
    main()
