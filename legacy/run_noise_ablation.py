import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from legacy.run_noise_robustness import BINARY_DATASETS, inject_random_noise_edges
from src.data import get_dataset, get_splits
from legacy.model_v1 import ParityGNN
from legacy.pruning_rwr import get_or_build_operators, strip_diagonal_and_rownorm


@torch.no_grad()
def eval_metric(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_binary: bool) -> float:
    scores, labels = logits[mask], y[mask]
    if is_binary:
        probs = scores.softmax(dim=-1)[:, 1].cpu().numpy()
        return float(roc_auc_score(labels.cpu().numpy(), probs))
    return float((scores.argmax(dim=-1) == labels).float().mean().item())


def eval_variant(
    dataset_name: str,
    noisy_edge_index: torch.Tensor,
    noise_ratio: float,
    variant_name: str,
    K: int,
    S: int,
    prune_mode: str,
    args,
    device: str,
):
    data, in_dim, out_dim = get_dataset(dataset_name)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    is_binary = dataset_name.lower() in BINARY_DATASETS

    x, y = data.x.to(device), data.y.to(device)
    cache_ds_name = (
        dataset_name.lower()
        if noise_ratio <= 0.0
        else f"{dataset_name.lower()}_noise{int(round(noise_ratio * 100))}"
    )

    scores, times = [], []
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
            K=K,
            S=S,
            alpha=args.alpha,
            top_m=args.top_m,
            prune_mode=prune_mode,
            prune_rule="or",
            cache_dir=args.cache_dir,
            use_cache=True,
            device=device,
            show_progress=False,
        )
        operators = [strip_diagonal_and_rownorm(op) for op in operators]

        tr_mask, va_mask, te_mask = tr_mask.to(device), va_mask.to(device), te_mask.to(device)
        model = ParityGNN(
            in_dim, args.hidden, out_dim, len(operators),
            dropout=args.dropout, fusion="tri_channel",
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

        best_val_score, best_val_loss, best_logits = -1.0, float("inf"), None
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
                    best_val_score, best_val_loss, best_logits = val_score, val_loss, logits

        times.append(time.time() - t0)
        scores.append(eval_metric(best_logits, y, te_mask, is_binary) * 100.0)

    return float(np.mean(scores)), float(np.std(scores)), float(np.mean(times))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cora", "amazon-ratings"])
    parser.add_argument("--noise_ratio", type=float, default=0.4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--top_m", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--save_csv", type=str, default="results/noise_ablation.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)

    variants = [
        ("NoPrune (K=0)", 0, 1, "prob"),
        ("Random (K=4, S=1)", 4, 1, "random"),
        ("Prob (K=4, S=5)", 4, 5, "prob"),
    ]

    rows = []
    for ds in args.datasets:
        data, _, _ = get_dataset(ds)
        noisy_ei = inject_random_noise_edges(
            data.edge_index,
            num_nodes=data.num_nodes,
            noise_ratio=args.noise_ratio,
            seed=args.seed + int(round(args.noise_ratio * 1000)),
        )
        print(f"\n========== {ds.upper()} (Noise {int(args.noise_ratio*100)}%) ==========")
        for vname, K, S, pmode in variants:
            mean, std, avg_t = eval_variant(
                ds, noisy_ei, args.noise_ratio, vname, K, S, pmode, args, device
            )
            rows.append({
                "dataset": ds,
                "noise_ratio": args.noise_ratio,
                "variant": vname,
                "mean": round(mean, 4),
                "std": round(std, 4),
                "avg_train_s": round(avg_t, 2),
            })
            print(f"{vname:<20} | {mean:6.2f} ± {std:4.2f}% | Train: {avg_t:.2f}s")

    file_exists = os.path.exists(args.save_csv)
    with open(args.save_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "noise_ratio", "variant", "mean", "std", "avg_train_s"]
        )
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved to {args.save_csv}")


if __name__ == "__main__":
    main()
