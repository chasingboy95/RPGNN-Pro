"""Random noise-edge robustness curve benchmark (5 models) and Figure 4 plotting."""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baselines import (
    ACMGCN,
    FSGNN,
    GNNGuard,
    H2GCNLite,
    precompute_fsgnn_views,
)
from src.config import get_hparams
from src.data import get_dataset, get_splits
from src.engine import set_seed, train_and_eval
from src.graph_ops import build_sym_norm_adj, inject_random_noise_edges
from src.model import ParityGNN
from src.operators import get_or_build_operators

OUR_MODEL_NAME = "ParityGNN"
DEFAULT_MODELS = [OUR_MODEL_NAME, "H2GCN-Lite", "ACM-GCN", "FSGNN", "GNNGuard"]


def plot_noise_curve(csv_path: str, out_prefix: str = "figures/fig4_noise_curve"):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    data_map = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            model = row["model"]
            p = int(round(float(row["noise_ratio"]) * 100))
            data_map.setdefault(ds, {}).setdefault(model, []).append(
                (p, float(row["mean"]), float(row["std"]))
            )

    style_cfg = {
        OUR_MODEL_NAME: dict(
            label=f"{OUR_MODEL_NAME} (Ours)",
            color="#c0392b",
            marker="*",
            ls="-",
            ms=9,
            lw=2.3,
        ),
        "H2GCN-Lite": dict(
            label="H2GCN-Lite",
            color="#2471a3",
            marker="o",
            ls="--",
            ms=6,
            lw=1.8,
        ),
        "ACM-GCN": dict(
            label="ACM-GCN",
            color="#1e8449",
            marker="s",
            ls="-.",
            ms=6,
            lw=1.8,
        ),
        "FSGNN": dict(
            label="FSGNN",
            color="#d68910",
            marker="^",
            ls=":",
            ms=6,
            lw=1.8,
        ),
        "GNNGuard": dict(
            label="GNNGuard",
            color="#7d3c98",
            marker="D",
            ls=(0, (3, 1, 1, 1)),
            ms=5.5,
            lw=1.8,
        ),
    }

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    panels = [
        ("roman-empire", "(a) Roman-Empire (Heterophilic)"),
        ("cora", "(b) Cora (Homophilic)"),
    ]

    for ax, (ds, title) in zip(axes, panels):
        for model_name, st in style_cfg.items():
            pts = sorted(data_map.get(ds, {}).get(model_name, []), key=lambda t: t[0])
            if not pts:
                continue
            xs = [t[0] for t in pts]
            ys = np.array([t[1] for t in pts])
            stds = np.array([t[2] for t in pts])
            ax.plot(
                xs,
                ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                markersize=st["ms"],
                linewidth=st["lw"],
            )
            ax.fill_between(xs, ys - stds, ys + stds, color=st["color"], alpha=0.12)

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Random Noise Edge Ratio (%)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.grid(True, linestyle="--", alpha=0.35)

    # Collect legend from the first panel that has plotted curves (works even for single-dataset runs)
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break

    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(5, len(handles)),
            frameon=False,
            bbox_to_anchor=(0.5, -0.02),
        )
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    plt.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    plt.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures to {out_prefix}.pdf and {out_prefix}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["roman-empire", "cora"],
        choices=["roman-empire", "amazon-ratings", "cora"],
    )
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS
    )
    parser.add_argument(
        "--noise_ratios",
        type=float,
        nargs="+",
        default=[0.0, 0.1, 0.2, 0.3, 0.4],
    )
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument(
        "--out_csv", type=str, default="results/noise_curve_5models.csv"
    )
    parser.add_argument("--fig_prefix", type=str, default="figures/fig4_noise_curve")
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")
    )

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    selected_models = list(dict.fromkeys(args.models))
    all_rows = []

    for ds_name in dict.fromkeys(args.datasets):
        hp = get_hparams(ds_name)
        data, in_dim, num_classes = get_dataset(ds_name, root=args.data_root)
        splits = get_splits(data, num_splits=args.splits, seed=args.seed)

        x = data.x.to(device)
        y = data.y.to(device)
        clean_ei = data.edge_index.to(device)
        n = data.num_nodes

        print(f"\n==================== {ds_name.upper()} ====================")
        for p in args.noise_ratios:
            t0 = time.perf_counter()
            scores = {m: [] for m in selected_models}

            # Single deterministic noisy graph per ratio shared by all models and splits
            noisy_ei = inject_random_noise_edges(
                clean_ei, n, noise_ratio=p, seed=args.seed
            )
            ds_cache_tag = (
                ds_name if p <= 0.0 else f"{ds_name}_noise{int(round(p * 100))}"
            )

            adj_no = (
                build_sym_norm_adj(noisy_ei, n, add_loops=False, device=device)
                if any(m in selected_models for m in ("H2GCN-Lite", "FSGNN"))
                else None
            )
            adj_sl = (
                build_sym_norm_adj(noisy_ei, n, add_loops=True, device=device)
                if any(m in selected_models for m in ("ACM-GCN", "FSGNN"))
                else None
            )
            views = (
                precompute_fsgnn_views(x, adj_no, adj_sl, num_hops=3)
                if "FSGNN" in selected_models
                else None
            )

            for s, (tr_mask, va_mask, te_mask) in enumerate(splits):
                seed = args.seed + s
                tr_m, va_m, te_m = (
                    tr_mask.to(device),
                    va_mask.to(device),
                    te_mask.to(device),
                )

                if OUR_MODEL_NAME in selected_models:
                    set_seed(seed)
                    op_dict = get_or_build_operators(
                        dataset_name=ds_cache_tag,
                        split_id=s,
                        edge_index=noisy_ei,
                        x=data.x,
                        y=data.y,
                        tr_mask=tr_mask,
                        num_nodes=n,
                        alpha=hp["alpha"],
                        temp=hp["temp"],
                        top_m=hp["top_m"],
                        zero_diag=True,
                        soft_mode="soft",
                        cache_dir=args.cache_dir,
                        use_cache=bool(args.cache_dir),
                        device=device,
                        show_progress=False,
                    )
                    ops = [op_dict["odd"], op_dict["even"], op_dict["pur"]]
                    m_ours = ParityGNN(
                        in_dim,
                        hp["hidden"],
                        num_classes,
                        num_ops=3,
                        dropout=hp["dropout"],
                        use_layernorm=True,
                    ).to(device)
                    sc, _ = train_and_eval(
                        m_ours,
                        lambda: m_ours(x, ops),
                        y,
                        tr_m,
                        va_m,
                        te_m,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                    )
                    scores[OUR_MODEL_NAME].append(sc)

                if "H2GCN-Lite" in selected_models:
                    set_seed(seed)
                    m_h2 = H2GCNLite(
                        in_dim, hp["hidden"], num_classes, dropout=hp["dropout"]
                    ).to(device)
                    sc, _ = train_and_eval(
                        m_h2,
                        lambda: m_h2(x, adj_no),
                        y,
                        tr_m,
                        va_m,
                        te_m,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                    )
                    scores["H2GCN-Lite"].append(sc)

                if "ACM-GCN" in selected_models:
                    set_seed(seed)
                    m_acm = ACMGCN(
                        in_dim, hp["hidden"], num_classes, dropout=hp["dropout"]
                    ).to(device)
                    sc, _ = train_and_eval(
                        m_acm,
                        lambda: m_acm(x, adj_sl),
                        y,
                        tr_m,
                        va_m,
                        te_m,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                    )
                    scores["ACM-GCN"].append(sc)

                if "FSGNN" in selected_models:
                    set_seed(seed)
                    m_fs = FSGNN(
                        in_dim,
                        hp["hidden"],
                        num_classes,
                        num_views=len(views),
                        dropout=hp["dropout"],
                    ).to(device)
                    sc, _ = train_and_eval(
                        m_fs,
                        lambda: m_fs(views),
                        y,
                        tr_m,
                        va_m,
                        te_m,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                    )
                    scores["FSGNN"].append(sc)

                if "GNNGuard" in selected_models:
                    set_seed(seed)
                    m_guard = GNNGuard(
                        in_dim,
                        hp["hidden"],
                        num_classes,
                        dropout=hp["dropout"],
                        p0=0.1,
                    ).to(device)
                    sc, _ = train_and_eval(
                        m_guard,
                        lambda: m_guard(x, noisy_ei),
                        y,
                        tr_m,
                        va_m,
                        te_m,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                    )
                    scores["GNNGuard"].append(sc)

            elapsed = time.perf_counter() - t0
            print(f"\n[Noise {int(round(p * 100)):2d}%] ({elapsed:.1f}s)")
            for m in selected_models:
                mean_v = float(np.mean(scores[m]))
                std_v = float(np.std(scores[m]))
                print(f"  {m:12s}: {mean_v:6.2f} ± {std_v:.2f}")
                all_rows.append(
                    {
                        "dataset": ds_name,
                        "model": m,
                        "noise_ratio": p,
                        "mean": round(mean_v, 4),
                        "std": round(std_v, 4),
                    }
                )

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "model", "noise_ratio", "mean", "std"]
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved CSV to {args.out_csv}")

    plot_noise_curve(args.out_csv, out_prefix=args.fig_prefix)


if __name__ == "__main__":
    main()
