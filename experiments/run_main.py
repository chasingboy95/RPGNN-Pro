"""Main benchmark runner for ParityGNN across clean and noisy node-classification datasets."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tqdm import tqdm

from src.config import ALL_DATASETS, get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import get_peak_mem_mb, reset_mem_stats, set_seed, sync_device, train_and_eval
from src.graph_ops import inject_random_noise_edges
from src.model import ParityGNN
from src.operators import get_or_build_operators


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["roman-empire"],
        choices=(*ALL_DATASETS, "all"),
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="full",
        choices=["full", "no_pur", "no_parity", "no_zd", "no_ln", "random_soft"],
    )
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--temp", type=float, default=None)
    parser.add_argument("--top_m", type=int, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--wd", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_ratio", type=float, default=0.0)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--no_cache", action="store_true")
    return parser.parse_args()


def resolve_hparams(ds: str, args) -> dict:
    hp = get_hparams(ds)
    for key in ("alpha", "temp", "top_m", "hidden", "dropout", "lr", "wd"):
        override = getattr(args, key)
        if override is not None:
            hp[key] = override
    return hp


def run_dataset(ds: str, args, device: str):
    ds = ds.lower()
    hp = resolve_hparams(ds, args)
    is_binary = is_binary_dataset(ds)
    metric_name = "ROC-AUC" if is_binary else "Acc"

    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    edge_index = inject_random_noise_edges(
        data.edge_index,
        num_nodes=data.num_nodes,
        noise_ratio=args.noise_ratio,
        seed=args.seed,
    )
    cache_ds = (
        ds
        if args.noise_ratio <= 0.0
        else f"{ds}_noise{int(round(args.noise_ratio * 100))}"
    )
    zero_diag = args.variant != "no_zd"
    soft_mode = "random" if args.variant == "random_soft" else "soft"
    use_layernorm = args.variant != "no_ln"
    need_all = args.variant == "no_parity"

    x, y = data.x.to(device), data.y.to(device)
    test_scores, pre_times, train_times = [], [], []
    reset_mem_stats(device)

    for split_id, (tr_mask, va_mask, te_mask) in tqdm(
        enumerate(splits), total=len(splits), desc=f"[{ds.upper()} | {args.variant}]"
    ):
        set_seed(args.seed + split_id)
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
            cache_dir=args.cache_dir,
            use_cache=not args.no_cache,
            device=device,
            show_progress=False,
        )
        if args.variant == "no_pur":
            ops = [op_dict["odd"], op_dict["even"]]
        elif args.variant == "no_parity":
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
            epochs=args.epochs,
            is_binary=is_binary,
        )
        train_times.append(train_s)
        test_scores.append(score)

    peak_mem = get_peak_mem_mb(device)
    noise_tag = (
        f" | noise={int(round(args.noise_ratio * 100))}%"
        if args.noise_ratio > 0
        else ""
    )
    print(
        f"[{ds.upper()} | ParityGNN-{args.variant}{noise_tag}] "
        f"{len(splits)}-Split {metric_name}: {np.mean(test_scores):.2f} ± {np.std(test_scores):.2f}% "
        f"| Pre: {np.mean(pre_times):.2f}s | Train: {np.mean(train_times):.2f}s | Mem: {peak_mem:.1f} MB"
    )


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = ALL_DATASETS if "all" in args.datasets else args.datasets
    for ds in dict.fromkeys(datasets):
        run_dataset(ds, args, device)


if __name__ == "__main__":
    main()
