"""Train node-classification baselines under the ParityGNN evaluation protocol."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import FAConv, GATConv, GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from src.data import get_dataset, get_splits
from src.model import MLPBaseline
from train import eval_metric


BINARY_DATASETS = {"minesweeper", "tolokers"}
ALL_DATASETS = (
    "texas", "cornell", "wisconsin", "actor",
    "roman-empire", "amazon-ratings", "minesweeper", "tolokers",
    "cora", "citeseer", "pubmed",
)


def build_norm_adj(edge_index, num_nodes, add_self_loops=True):
    indices, weights = gcn_norm(
        edge_index, num_nodes=num_nodes, add_self_loops=add_self_loops,
        dtype=torch.float32,
    )
    return torch.sparse_coo_tensor(
        indices, weights, (num_nodes, num_nodes)
    ).coalesce()


class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim, cached=True)
        self.conv2 = GCNConv(hidden_dim, out_dim, cached=True)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout, heads=8):
        super().__init__()
        head_dim = max(1, hidden_dim // heads)
        self.conv1 = GATConv(in_dim, head_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(head_dim * heads, out_dim, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class FAGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout, eps=0.3, num_layers=2):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            FAConv(hidden_dim, eps=eps, dropout=dropout, cached=True)
            for _ in range(num_layers)
        )
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h0 = self.lin1(x).relu()
        h = h0
        for conv in self.convs:
            h = conv(h, h0, edge_index)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GPRGNN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout, K=10, alpha=0.1):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        gamma = alpha * (1 - alpha) ** np.arange(K + 1)
        gamma[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(gamma, dtype=torch.float32))

    def forward(self, x, adj):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = self.lin1(x).relu()
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        out = self.gamma[0] * h
        for weight in self.gamma[1:]:
            h = torch.sparse.mm(adj, h)
            out = out + weight * h
        return out


class H2GCNLite(nn.Module):
    """Ego, one-hop and two-step propagation with the supplied lightweight design."""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout):
        super().__init__()
        self.emb = nn.Linear(in_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim * 3, out_dim)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h0 = self.emb(x).relu()
        h1 = torch.sparse.mm(adj, h0)
        h2 = torch.sparse.mm(adj, h1)
        z = torch.cat((h0, h1, h2), dim=-1)
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.classifier(z)


MODELS = {
    "mlp": MLPBaseline, "gcn": GCN, "gat": GAT, "fagcn": FAGCN,
    "gprgnn": GPRGNN, "h2gcn": H2GCNLite,
}
MODEL_LABELS = {
    "mlp": "MLP", "gcn": "GCN", "gat": "GAT", "fagcn": "FAGCN",
    "gprgnn": "GPR-GNN", "h2gcn": "H2GCN-Lite",
}
FIELDS = (
    "dataset", "model", "metric", "mean", "std", "avg_train_s", "peak_mem_mb",
    "hidden", "dropout", "lr", "wd", "epochs", "num_splits", "seed",
)


def run_one(dataset_name, model_name, args, device):
    data, in_dim, out_dim = get_dataset(dataset_name)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    is_binary = dataset_name in BINARY_DATASETS
    x, y = data.x.to(device), data.y.to(device)
    edge_index = data.edge_index.to(device)
    graph = edge_index
    if model_name in {"gprgnn", "h2gcn"}:
        graph = build_norm_adj(edge_index, data.num_nodes, model_name == "gprgnn")
    use_cuda = x.is_cuda
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    scores, train_times = [], []
    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        torch.manual_seed(args.seed + split_id)
        tr_mask, va_mask, te_mask = (
            mask.to(device) for mask in (tr_mask, va_mask, te_mask)
        )
        model = MODELS[model_name](in_dim, args.hidden, out_dim, args.dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        best_key = (-1.0, float("-inf"))
        best_logits = None
        start = time.perf_counter()

        for _ in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(x, graph)
            loss = F.cross_entropy(logits[tr_mask], y[tr_mask])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                logits = model(x, graph)
                val_loss = F.cross_entropy(logits[va_mask], y[va_mask]).item()
                key = (eval_metric(logits, y, va_mask, is_binary), -val_loss)
                if key > best_key:
                    best_key, best_logits = key, logits

        score = 100 * eval_metric(best_logits, y, te_mask, is_binary)
        train_times.append(time.perf_counter() - start)
        scores.append(score)
        print(
            f"[{dataset_name}/{MODEL_LABELS[model_name]}] "
            f"Split {split_id + 1}/{len(splits)} | Val {100 * best_key[0]:.2f}% "
            f"| Test {score:.2f}% | {train_times[-1]:.2f}s",
            flush=True,
        )

    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0
    return {
        "dataset": dataset_name, "model": MODEL_LABELS[model_name],
        "metric": "ROC-AUC" if is_binary else "Accuracy",
        "mean": float(np.mean(scores)), "std": float(np.std(scores)),
        "avg_train_s": float(np.mean(train_times)), "peak_mem_mb": peak_mem,
        **{key: getattr(args, key) for key in FIELDS[7:]},
    }


def markdown_table(rows):
    present_models = {row["model"] for row in rows}
    models = [label for label in MODEL_LABELS.values() if label in present_models]
    # Keep the latest configuration for each dataset/model visible in the table.
    grouped = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["metric"]), {})[row["model"]] = row
    lines = [
        "| Dataset | Metric | " + " | ".join(models) + " |",
        "| :--- | :--- | " + " | ".join(":---:" for _ in models) + " |",
    ]
    for (dataset, metric), model_rows in grouped.items():
        cells = []
        for model in models:
            row = model_rows.get(model)
            if row:
                mean, std = float(row["mean"]), float(row["std"])
                cells.append(f"{mean:.2f} ± {std:.2f}")
            else:
                cells.append("—")
        lines.append(f"| {dataset} | {metric} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_result(row, csv_path, md_path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    has_header = csv_path.exists() and csv_path.stat().st_size > 0
    if has_header:
        with csv_path.open(newline="", encoding="utf-8") as file:
            if tuple(csv.DictReader(file).fieldnames or ()) != FIELDS:
                raise ValueError(f"Unexpected CSV columns in {csv_path}")
    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if not has_header:
            writer.writeheader()
        writer.writerow(row)
    with csv_path.open(newline="", encoding="utf-8") as file:
        summary = markdown_table(list(csv.DictReader(file)))
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(summary + "\n", encoding="utf-8")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=(*ALL_DATASETS, "all"),
        default=["texas", "wisconsin", "actor", "cora"],
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_csv", type=Path, default=Path("results/baselines.csv"))
    parser.add_argument("--save_md", type=Path)
    args = parser.parse_args()
    if min(args.hidden, args.epochs, args.num_splits) < 1:
        parser.error("--hidden, --epochs and --num_splits must be positive")
    args.save_md = args.save_md or args.save_csv.with_suffix(".md")
    if args.save_csv.resolve() == args.save_md.resolve():
        parser.error("--save_csv and --save_md need distinct paths")
    return args


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = ALL_DATASETS if "all" in args.datasets else args.datasets
    for dataset in dict.fromkeys(datasets):
        for model in dict.fromkeys(args.models):
            row = run_one(dataset, model, args, device)
            summary = save_result(row, args.save_csv, args.save_md)
            print(
                f"[{dataset}/{row['model']}] {row['metric']}: "
                f"{row['mean']:.2f} ± {row['std']:.2f}%",
                flush=True,
            )
    print("\n" + summary)


if __name__ == "__main__":
    main()
