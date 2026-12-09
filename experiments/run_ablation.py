"""Component ablation study for ParityGNN on clean and noisy graphs."""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.config import get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import set_seed, sync_device, train_and_eval
from src.graph_ops import inject_random_noise_edges
from src.model import ParityGNN
from src.operators import get_or_build_operators

ALL_VARIANTS = ["full", "no_parity", "no_pur", "no_zd", "no_ln", "random_soft"]


def run_single(
    dataset: str,
    variant: str,
    noise_ratio: float,
    epochs: int,
    num_splits: int,
    seed: int,
    cache_dir: str,
    device: str,
) -> dict:
    ds = dataset.lower()
    hp = get_hparams(ds)
    is_binary = is_binary_dataset(ds)

    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=num_splits, seed=seed)
    edge_index = inject_random_noise_edges(
        data.edge_index,
        num_nodes=data.num_nodes,
        noise_ratio=noise_ratio,
        seed=seed,
    )

    cache_ds = (
        ds if noise_ratio <= 0.0 else f"{ds}_noise{int(round(noise_ratio * 100))}"
    )
    zero_diag = variant != "no_zd"
    soft_mode = "random" if variant == "random_soft" else "soft"
    use_layernorm = variant != "no_ln"
    need_all = variant == "no_parity"

    x, y = data.x.to(device), data.y.to(device)
    scores, pre_times, train_times = [], [], []

    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        set_seed(seed + split_id)
        sync_device(device)
        t0 = time.perf_counter()
        op_dict = get_or_build_operators(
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
            need_all=need_all,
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

        sync_device(device)
        pre_times.append(time.perf_counter() - t0)

        tr_m, va_m, te_m = tr_mask.to(device), va_mask.to(device), te_mask.to(device)
        model = ParityGNN(
            in_dim,
            hp["hidden"],
            out_dim,
            num_ops=len(ops),
            dropout=hp["dropout"],
            use_layernorm=use_layernorm,
        ).to(device)
        score, train_s = train_and_eval(
            model,
            lambda: model(x, ops),
            y,
            tr_m,
            va_m,
            te_m,
            lr=hp["lr"],
            wd=hp["wd"],
            epochs=epochs,
            is_binary=is_binary,
        )
        scores.append(score)
        train_times.append(train_s)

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
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--save_csv", type=str, default="results/v2_ablation.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    file_exists = os.path.exists(args.save_csv) and os.path.getsize(args.save_csv) > 0
    fieldnames = [
        "dataset",
        "noise_ratio",
        "variant",
        "mean",
        "std",
        "avg_pre_s",
        "avg_train_s",
    ]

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
