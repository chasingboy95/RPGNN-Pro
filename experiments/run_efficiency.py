"""Efficiency benchmark (params, cold/cached preprocessing time, training time, peak GPU memory)."""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.baselines import (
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
from src.config import get_hparams
from src.data import get_dataset, get_splits
from src.engine import (
    count_params,
    get_peak_mem_mb,
    reset_mem_stats,
    set_seed,
    sync_device,
)
from src.graph_ops import build_sym_norm_adj
from src.model import ParityGNN
from src.operators import clear_operator_memory_cache, get_or_build_operators

ALL_MODELS = [
    "MLP",
    "GCN",
    "GAT",
    "FAGCN",
    "GPR-GNN",
    "H2GCN-Lite",
    "FSGNN",
    "ACM-GCN",
    "GloGNN",
    "GNNGuard",
    "ParityGNN",
]


def measure_single_model(
    model_name: str,
    ds_name: str,
    data,
    tr_mask: torch.Tensor,
    va_mask: torch.Tensor,
    in_dim: int,
    out_dim: int,
    hp: dict,
    epochs: int,
    seed: int,
    cache_dir: str,
    device: str,
) -> dict:
    n = data.num_nodes
    x = data.x.to(device)
    y = data.y.to(device)
    edge_index = data.edge_index.to(device)
    tr_m = tr_mask.to(device)
    va_m = va_mask.to(device)

    set_seed(seed)
    reset_mem_stats(device)
    sync_device(device)
    t0 = time.perf_counter()

    # 1. Cold preprocessing
    prep = None
    if model_name in ("MLP", "GCN", "GAT", "FAGCN", "GNNGuard"):
        prep = edge_index
    elif model_name in ("GPR-GNN", "ACM-GCN", "GloGNN"):
        prep = build_sym_norm_adj(edge_index, n, add_loops=True, device=device)
    elif model_name == "H2GCN-Lite":
        prep = build_sym_norm_adj(edge_index, n, add_loops=False, device=device)
    elif model_name == "FSGNN":
        adj_no = build_sym_norm_adj(edge_index, n, add_loops=False, device=device)
        adj_sl = build_sym_norm_adj(edge_index, n, add_loops=True, device=device)
        prep = precompute_fsgnn_views(x, adj_no, adj_sl, num_hops=3)
    elif model_name == "ParityGNN":
        op_dict = get_or_build_operators(
            dataset_name=ds_name,
            split_id=0,
            edge_index=data.edge_index,
            x=data.x,
            y=data.y,
            tr_mask=tr_mask,
            num_nodes=n,
            alpha=hp["alpha"],
            temp=hp["temp"],
            top_m=hp["top_m"],
            zero_diag=True,
            soft_mode="soft",
            need_all=False,
            cache_dir=cache_dir,
            use_cache=False,
            device=device,
            show_progress=False,
        )
        prep = [op_dict["odd"], op_dict["even"], op_dict["pur"]]
    else:
        raise ValueError(f"Unknown model: {model_name}")

    sync_device(device)
    prep_cold_s = time.perf_counter() - t0

    # Hot-cache disk load timing (populates cache if missing, clears RAM cache, then times disk load)
    prep_cached_s = 0.0
    if model_name == "ParityGNN":
        set_seed(seed)
        _ = get_or_build_operators(
            dataset_name=ds_name,
            split_id=0,
            edge_index=data.edge_index,
            x=data.x,
            y=data.y,
            tr_mask=tr_mask,
            num_nodes=n,
            alpha=hp["alpha"],
            temp=hp["temp"],
            top_m=hp["top_m"],
            zero_diag=True,
            soft_mode="soft",
            need_all=False,
            cache_dir=cache_dir,
            use_cache=True,
            device=device,
            show_progress=False,
        )
        clear_operator_memory_cache()
        set_seed(seed)
        sync_device(device)
        t_hot = time.perf_counter()
        op_dict_hot = get_or_build_operators(
            dataset_name=ds_name,
            split_id=0,
            edge_index=data.edge_index,
            x=data.x,
            y=data.y,
            tr_mask=tr_mask,
            num_nodes=n,
            alpha=hp["alpha"],
            temp=hp["temp"],
            top_m=hp["top_m"],
            zero_diag=True,
            soft_mode="soft",
            need_all=False,
            cache_dir=cache_dir,
            use_cache=True,
            device=device,
            show_progress=False,
        )
        prep = [op_dict_hot["odd"], op_dict_hot["even"], op_dict_hot["pur"]]
        sync_device(device)
        prep_cached_s = time.perf_counter() - t_hot

    # 2. Model construction & training timing
    h, d = hp["hidden"], hp["dropout"]
    if model_name == "MLP":
        model = MLP(in_dim, h, out_dim, dropout=d).to(device)
        fwd = lambda: model(x)
    elif model_name == "GCN":
        model = GCN(in_dim, h, out_dim, dropout=d).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "GAT":
        model = GAT(in_dim, h, out_dim, dropout=d).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "FAGCN":
        model = FAGCN(in_dim, h, out_dim, dropout=d).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "GPR-GNN":
        model = GPRGNN(in_dim, h, out_dim, dropout=d, alpha=hp["alpha"]).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "H2GCN-Lite":
        model = H2GCNLite(in_dim, h, out_dim, dropout=d).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "FSGNN":
        model = FSGNN(in_dim, h, out_dim, num_views=len(prep), dropout=d).to(device)
        fwd = lambda: model(prep)
    elif model_name == "ACM-GCN":
        model = ACMGCN(in_dim, h, out_dim, dropout=d).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "GloGNN":
        model = GloGNN(
            in_dim, h, out_dim, num_nodes=n, dropout=d, alpha=hp["alpha"]
        ).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "GNNGuard":
        model = GNNGuard(in_dim, h, out_dim, dropout=d, p0=0.1).to(device)
        fwd = lambda: model(x, prep)
    elif model_name == "ParityGNN":
        model = ParityGNN(
            in_dim, h, out_dim, num_ops=3, dropout=d, use_layernorm=True
        ).to(device)
        fwd = lambda: model(x, prep)

    params_count = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])

    # Warmup 5 epochs to stabilize CUDA kernels
    for _ in range(min(5, epochs)):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(fwd()[tr_m], y[tr_m])
        loss.backward()
        opt.step()

    sync_device(device)
    t_train = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        out = fwd()
        loss = F.cross_entropy(out[tr_m], y[tr_m])
        loss.backward()
        opt.step()
        model.eval()
        with torch.inference_mode():
            _ = fwd()[va_m]
    sync_device(device)
    train_s = time.perf_counter() - t_train
    peak_mem_mb = get_peak_mem_mb(device)

    return {
        "params": params_count,
        "prep_cold_s": round(prep_cold_s, 3),
        "prep_cached_s": round(prep_cached_s, 3),
        "train_s": round(train_s, 3),
        "total_cold_s": round(prep_cold_s + train_s, 3),
        "peak_mem_mb": peak_mem_mb,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=str, default="roman-empire,amazon-ratings")
    parser.add_argument("--models", type=str, default=",".join(ALL_MODELS))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument(
        "--save_csv", type=str, default="results/efficiency_10models.csv"
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)

    rows = []
    for ds in datasets:
        hp = get_hparams(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        tr_mask, va_mask, _ = splits[0]

        print(
            f"\n================ EFFICIENCY BENCHMARK: {ds.upper()} (N={data.num_nodes}) ================"
        )
        print(
            f"{'Model':<12} | {'Params':>9} | {'PrepCold(s)':>11} | {'PrepCache(s)':>12} | {'Train(s)':>9} | {'PeakMem(MB)':>11}"
        )
        print("-" * 86)

        for m in models:
            res = measure_single_model(
                m,
                ds,
                data,
                tr_mask,
                va_mask,
                in_dim,
                out_dim,
                hp,
                args.epochs,
                args.seed,
                args.cache_dir,
                device,
            )
            print(
                f"{m:<12} | {res['params']:>9,d} | {res['prep_cold_s']:>11.3f} | {res['prep_cached_s']:>12.3f} | {res['train_s']:>9.3f} | {res['peak_mem_mb']:>11.1f}"
            )
            rows.append({"dataset": ds, "model": m, **res})

    with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "model",
                "params",
                "prep_cold_s",
                "prep_cached_s",
                "train_s",
                "total_cold_s",
                "peak_mem_mb",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved efficiency table to {args.save_csv}")


if __name__ == "__main__":
    main()
