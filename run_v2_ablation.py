import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from run_noise_robustness import BINARY_DATASETS, inject_random_noise_edges
from src.data import get_dataset, get_splits
from src.paritygnn_v2 import ParityGNNv2, get_or_build_v2_operators

# 统一的三组超参协议（与 11 数据集主实验完全一致）
MODERN_HETERO = {"roman-empire", "amazon-ratings", "minesweeper", "tolokers"}
HOMOPHILIC = {"cora", "citeseer", "pubmed"}

ALL_VARIANTS = ["full", "no_parity", "no_pur", "no_zd", "no_ln", "random_soft"]


def get_hparams(dataset: str):
    ds = dataset.lower()
    if ds in MODERN_HETERO:
        return dict(
            alpha=0.5, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
        )
    if ds in HOMOPHILIC:
        return dict(
            alpha=0.15, temp=0.2, top_m=32, hidden=64, dropout=0.6, lr=0.01, wd=5e-4
        )
    return dict(alpha=0.5, temp=0.2, top_m=32, hidden=64, dropout=0.6, lr=0.01, wd=5e-4)


@torch.no_grad()
def eval_metric(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_binary: bool
) -> float:
    scores, labels = logits[mask], y[mask]
    if is_binary:
        probs = scores.softmax(dim=-1)[:, 1].cpu().numpy()
        return float(roc_auc_score(labels.cpu().numpy(), probs))
    return float((scores.argmax(dim=-1) == labels).float().mean().item())


def run_single(
    dataset: str,
    variant: str,
    noise_ratio: float,
    epochs: int,
    num_splits: int,
    seed: int,
    cache_dir: str,
    device: str,
):
    ds = dataset.lower()
    hp = get_hparams(ds)
    is_binary = ds in BINARY_DATASETS

    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=num_splits, seed=seed)
    edge_index = inject_random_noise_edges(
        data.edge_index,
        num_nodes=data.num_nodes,
        noise_ratio=noise_ratio,
        seed=seed + int(round(noise_ratio * 1000)),
    )

    cache_ds = (
        ds if noise_ratio <= 0.0 else f"{ds}_noise{int(round(noise_ratio * 100))}"
    )
    zero_diag = variant != "no_zd"
    soft_mode = "random" if variant == "random_soft" else "soft"
    use_layernorm = variant != "no_ln"

    x, y = data.x.to(device), data.y.to(device)
    scores, pre_times, train_times = [], [], []

    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        torch.manual_seed(seed + split_id)
        t0 = time.time()
        op_dict = get_or_build_v2_operators(
            dataset_name=cache_ds,
            split_id=split_id,
            edge_index=edge_index,
            x=data.x,
            y=data.y,
            tr_mask=tr_mask,
            num_nodes=data.num_nodes,
            alpha=hp["alpha"],
            temp=hp["temp"],
            top_m=hp["top_m"],
            zero_diag=zero_diag,
            soft_mode=soft_mode,
            cache_dir=cache_dir,
            use_cache=True,
            device=device,
            show_progress=False,
        )
        if variant == "no_pur":
            ops = [op_dict["odd"], op_dict["even"]]
        elif variant == "no_parity":
            ops = [op_dict["all"], op_dict["pur"]]
        else:
            ops = [op_dict["odd"], op_dict["even"], op_dict["pur"]]

        if device == "cuda":
            torch.cuda.synchronize()
        pre_times.append(time.time() - t0)

        tr_mask, va_mask, te_mask = (
            tr_mask.to(device),
            va_mask.to(device),
            te_mask.to(device),
        )
        model = ParityGNNv2(
            in_dim,
            hp["hidden"],
            out_dim,
            num_ops=len(ops),
            dropout=hp["dropout"],
            use_layernorm=use_layernorm,
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=hp["lr"], weight_decay=hp["wd"]
        )

        best_val_score, best_val_loss, best_logits = -1.0, float("inf"), None
        t1 = time.time()
        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            out = model(x, ops)
            loss = F.cross_entropy(out[tr_mask], y[tr_mask])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                logits = model(x, ops)
                val_loss = F.cross_entropy(logits[va_mask], y[va_mask]).item()
                val_score = eval_metric(logits, y, va_mask, is_binary)
                if (val_score, -val_loss) > (best_val_score, -best_val_loss):
                    best_val_score, best_val_loss, best_logits = (
                        val_score,
                        val_loss,
                        logits,
                    )

        train_times.append(time.time() - t1)
        scores.append(eval_metric(best_logits, y, te_mask, is_binary) * 100.0)

    return {
        "dataset": ds,
        "noise_ratio": noise_ratio,
        "variant": variant,
        "mean": round(float(np.mean(scores)), 4),
        "std": round(float(np.std(scores)), 4),
        "avg_pre_s": round(float(np.mean(pre_times)), 2),
        "avg_train_s": round(float(np.mean(train_times)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["roman-empire", "amazon-ratings", "minesweeper", "cornell", "cora"],
    )
    parser.add_argument(
        "--variants", nargs="+", default=ALL_VARIANTS, choices=ALL_VARIANTS
    )
    parser.add_argument("--noise_ratio", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache_v2")
    parser.add_argument("--save_csv", type=str, default="results/v2_ablation.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    file_exists = os.path.exists(args.save_csv)
    fieldnames = [
        "dataset",
        "noise_ratio",
        "variant",
        "mean",
        "std",
        "avg_pre_s",
        "avg_train_s",
    ]

    all_rows = []
    for ds in args.datasets:
        print(
            f"\n========== {ds.upper()} (noise={int(round(args.noise_ratio * 100))}%) =========="
        )
        for v in args.variants:
            row = run_single(
                ds,
                v,
                args.noise_ratio,
                args.epochs,
                args.num_splits,
                args.seed,
                args.cache_dir,
                device,
            )
            all_rows.append(row)
            print(
                f"{v:<12} | {row['mean']:6.2f} ± {row['std']:4.2f}% "
                f"| Pre: {row['avg_pre_s']:5.2f}s | Train: {row['avg_train_s']:5.2f}s"
            )
            with open(args.save_csv, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                    file_exists = True
                writer.writerow(row)

    print(f"\nAll results appended to {args.save_csv}")


if __name__ == "__main__":
    main()
