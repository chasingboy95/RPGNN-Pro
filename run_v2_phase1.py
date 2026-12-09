import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from run_noise_robustness import BINARY_DATASETS, inject_random_noise_edges
from src.data import get_dataset, get_splits
from src.paritygnn_v2 import ParityGNNv2, get_or_build_v2_operators


@torch.no_grad()
def eval_metric(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_binary: bool
) -> float:
    scores, labels = logits[mask], y[mask]
    if is_binary:
        probs = scores.softmax(dim=-1)[:, 1].cpu().numpy()
        return float(roc_auc_score(labels.cpu().numpy(), probs))
    return float((scores.argmax(dim=-1) == labels).float().mean().item())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument(
        "--variant",
        type=str,
        default="full",
        choices=["full", "no_pur", "no_parity", "no_gate", "no_ln", "random_soft"],
    )
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temp", type=float, default=0.5)
    parser.add_argument("--top_m", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_ratio", type=float, default=0.0)
    parser.add_argument("--cache_dir", type=str, default="./cache_v2")
    parser.add_argument("--no_cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ds = args.dataset.lower()
    is_binary = ds in BINARY_DATASETS
    metric_name = "ROC-AUC" if is_binary else "Acc"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    edge_index = inject_random_noise_edges(
        data.edge_index,
        num_nodes=data.num_nodes,
        noise_ratio=args.noise_ratio,
        seed=args.seed + int(round(args.noise_ratio * 1000)),
    )
    cache_ds = (
        ds
        if args.noise_ratio <= 0.0
        else f"{ds}_noise{int(round(args.noise_ratio * 100))}"
    )
    soft_mode = "random" if args.variant == "random_soft" else "soft"

    x, y = data.x.to(device), data.y.to(device)
    test_scores, pre_times, train_times = [], [], []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for split_id, (tr_mask, va_mask, te_mask) in tqdm(
        enumerate(splits), total=len(splits), desc=f"[{ds.upper()} | {args.variant}]"
    ):
        torch.manual_seed(args.seed + split_id)
        t0 = time.time()
        op_dict = get_or_build_v2_operators(
            dataset_name=cache_ds,
            split_id=split_id,
            edge_index=edge_index,
            x=data.x,
            y=data.y,
            tr_mask=tr_mask,
            num_nodes=data.num_nodes,
            alpha=args.alpha,
            temp=args.temp,
            top_m=args.top_m,
            soft_mode=soft_mode,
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
            args.hidden,
            out_dim,
            num_ops=len(ops),
            dropout=args.dropout,
            use_gate=(args.variant != "no_gate"),
            use_layernorm=(args.variant != "no_ln"),
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.wd
        )

        best_val_score, best_val_loss, best_logits = -1.0, float("inf"), None
        t1 = time.time()
        for _ in range(args.epochs):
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
        test_scores.append(eval_metric(best_logits, y, te_mask, is_binary) * 100.0)

    peak_mem = (
        torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    )
    noise_tag = (
        f" | noise={int(round(args.noise_ratio * 100))}%"
        if args.noise_ratio > 0
        else ""
    )
    print(
        f"[{ds.upper()} | ParityGNNv2-{args.variant}{noise_tag}] "
        f"10-Split {metric_name}: {np.mean(test_scores):.2f} ± {np.std(test_scores):.2f}% "
        f"| Pre: {np.mean(pre_times):.2f}s | Train: {np.mean(train_times):.2f}s | Mem: {peak_mem:.1f} MB"
    )


if __name__ == "__main__":
    main()
