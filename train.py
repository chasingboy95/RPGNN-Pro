import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*torch\.jit\.script.*is deprecated.*",
    category=FutureWarning,
)
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data import get_dataset, get_splits
from src.model import RPGNN
from src.pruning_rwr import (
    build_multiscale_rwr_operators,
    get_or_build_operators,
    get_warmup_features,
    strip_diagonal_and_rownorm,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="texas")
    parser.add_argument("--K", type=int, default=4, help="Pruning depth")
    parser.add_argument(
        "--S", type=int, default=5, help="Monte Carlo samples per depth"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.5, help="RWR restart probability"
    )
    parser.add_argument(
        "--top_m", type=int, default=32, help="Top-M neighbors per node"
    )
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.6)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--use_mlp_warmup", action="store_true", default=True)
    parser.add_argument(
        "--prune_mode",
        type=str,
        default="prob",
        choices=["prob", "deterministic", "random"],
    )
    parser.add_argument("--prune_rule", type=str, default="or", choices=["or", "and"])
    parser.add_argument(
        "--fusion", type=str, default="gating", choices=["gating", "concat"]
    )
    parser.add_argument(
        "--no_k0", action="store_true", help="Ablation: remove k=0 original graph"
    )
    parser.add_argument(
        "--zero_diag",
        action="store_true",
        help="Strip diagonal self-weight from RWR operators",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{args.dataset.upper()}] Loading dataset (device={device})...", flush=True)
    data, in_dim, out_dim = get_dataset(args.dataset)
    splits = get_splits(data, num_splits=10, seed=42)
    print(
        f"[{args.dataset.upper()}] Nodes={data.num_nodes}, Edges={data.num_edges}, "
        f"Feats={in_dim}, Classes={out_dim} | Device={device}",
        flush=True,
    )

    x, y = data.x.to(device), data.y.to(device)
    test_accs, pre_times, train_times = [], [], []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    split_pbar = tqdm(
        enumerate(splits), total=len(splits), desc=f"[{args.dataset.upper()}] Splits"
    )
    for split_id, (tr_mask, va_mask, te_mask) in split_pbar:
        torch.manual_seed(42 + split_id)
        tr_mask, va_mask, te_mask = (
            tr_mask.to(device),
            va_mask.to(device),
            te_mask.to(device),
        )

        # 1. 静态预处理：MLP 预热 + 蒙特卡洛期望 RWR
        t0 = time.time()
        h_sim = (
            get_warmup_features(
                x, y, tr_mask, va_mask, device=device, show_progress=True
            )
            if args.use_mlp_warmup
            else x
        )
        operators = build_multiscale_rwr_operators(
            data.edge_index,
            h_sim,
            data.num_nodes,
            K=args.K,
            S=args.S,
            alpha=args.alpha,
            top_m=args.top_m,
            prune_mode=args.prune_mode,
            prune_rule=args.prune_rule,
            device=device,
            show_progress=True,
        )
        if args.zero_diag:
            operators = [strip_diagonal_and_rownorm(op) for op in operators]
        if args.no_k0 and len(operators) > 1:
            operators = operators[1:]
        pre_time = time.time() - t0
        pre_times.append(pre_time)

        # 2. 训练 RPGNN
        model = RPGNN(
            in_dim, args.hidden, out_dim, len(operators), args.dropout, args.fusion
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.wd
        )

        best_val, best_test = 0.0, 0.0
        t1 = time.time()
        epoch_pbar = tqdm(
            range(args.epochs),
            desc=f"Split {split_id + 1}/{len(splits)} Train",
            leave=False,
        )
        for epoch in epoch_pbar:
            model.train()
            optimizer.zero_grad()
            out = model(x, operators)
            loss = F.cross_entropy(out[tr_mask], y[tr_mask])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                pred = model(x, operators).argmax(dim=-1)
                val_acc = (pred[va_mask] == y[va_mask]).float().mean().item()
                if val_acc > best_val:
                    best_val = val_acc
                    best_test = (pred[te_mask] == y[te_mask]).float().mean().item()

            if (epoch + 1) % 20 == 0 or epoch == args.epochs - 1:
                epoch_pbar.set_postfix(
                    loss=f"{loss.item():.3f}",
                    val=f"{best_val * 100:.1f}%",
                    test=f"{best_test * 100:.1f}%",
                    refresh=False,
                )

        train_time = time.time() - t1
        train_times.append(train_time)
        test_accs.append(best_test * 100.0)
        split_pbar.set_postfix(avg_test=f"{np.mean(test_accs):.2f}%", refresh=False)
        tqdm.write(
            f"[Split {split_id + 1:02d}/{len(splits)}] "
            f"Pre: {pre_time:.2f}s | Train: {train_time:.2f}s | "
            f"Best Val: {best_val * 100:.2f}% | Test: {best_test * 100:.2f}%"
        )

    peak_mem = (
        torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    )
    print(
        f"\n[{args.dataset.upper()}] 10-Split Test Acc: {np.mean(test_accs):.2f} ± {np.std(test_accs):.2f}%"
    )
    print(
        f"Avg Preprocess Time: {np.mean(pre_times):.2f}s | Avg Train Time: {np.mean(train_times):.2f}s | Peak GPU Mem: {peak_mem:.1f} MB"
    )


if __name__ == "__main__":
    main()
