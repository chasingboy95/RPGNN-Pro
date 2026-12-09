"""Hyperparameter sensitivity sweep (alpha, tau, M) and Figure 3 plotting."""

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import get_hparams
from src.data import get_dataset, get_splits
from src.engine import set_seed, train_and_eval
from src.model import ParityGNN
from src.operators import get_or_build_operators

SWEEP_GRID = {
    "alpha": [0.1, 0.3, 0.5, 0.7],
    "temp": [0.1, 0.2, 0.5, 1.0],
    "top_m": [8, 16, 32, 64],
}


def eval_config(
    dataset: str,
    alpha: float,
    temp: float,
    top_m: int,
    epochs: int,
    num_splits: int,
    seed: int,
    cache_dir: str,
    device: str,
):
    ds = dataset.lower()
    hp = get_hparams(ds)
    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=num_splits, seed=seed)
    x, y = data.x.to(device), data.y.to(device)

    scores = []
    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        set_seed(seed + split_id)
        op_dict = get_or_build_operators(
            dataset_name=ds,
            split_id=split_id,
            edge_index=data.edge_index,
            x=data.x,
            y=data.y,
            tr_mask=tr_mask,
            num_nodes=data.num_nodes,
            alpha=alpha,
            temp=temp,
            top_m=top_m,
            zero_diag=True,
            soft_mode="soft",
            cache_dir=cache_dir,
            use_cache=True,
            device=device,
            show_progress=False,
        )
        ops = [op_dict["odd"], op_dict["even"], op_dict["pur"]]
        tr_m, va_m, te_m = tr_mask.to(device), va_mask.to(device), te_mask.to(device)

        model = ParityGNN(
            in_dim,
            hp["hidden"],
            out_dim,
            num_ops=len(ops),
            dropout=hp["dropout"],
            use_layernorm=True,
        ).to(device)
        te_acc, _ = train_and_eval(
            model,
            lambda: model(x, ops),
            y,
            tr_m,
            va_m,
            te_m,
            lr=hp["lr"],
            wd=hp["wd"],
            epochs=epochs,
            is_binary=False,
        )
        scores.append(te_acc)

    return round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4)


def plot_sensitivity(rows, out_path: str = "figures/fig3_sensitivity.pdf"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.75), dpi=300)
    param_meta = [
        ("alpha", r"(a) Teleportation $\alpha$", r"$\alpha$"),
        ("temp", r"(b) Soft Temperature $\tau$", r"$\tau$"),
        ("top_m", r"(c) Top-$M$ Sparsity $M$", r"$M$"),
    ]
    ds_styles = {
        "roman-empire": ("Roman-Empire (Heterophilic)", "#C0392B", "o"),
        "cora": ("Cora (Homophilic)", "#1F618D", "s"),
    }

    for ax, (param, title, xlabel) in zip(axes, param_meta):
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)

        for ds, (label, color, marker) in ds_styles.items():
            sub = [r for r in rows if r["dataset"] == ds and r["param"] == param]
            xs = [str(r["value"]) for r in sub]
            ys = [r["mean"] for r in sub]
            es = [r["std"] for r in sub]
            target_ax = ax if ds == "roman-empire" else ax_r
            target_ax.errorbar(
                xs,
                ys,
                yerr=es,
                marker=marker,
                color=color,
                linewidth=1.6,
                capsize=3,
                markersize=5.5,
                label=label,
            )
            target_ax.tick_params(axis="y", colors=color, labelsize=8.2)

        ax.set_title(title, pad=6)
        ax.set_xlabel(xlabel)
        if param == "alpha":
            ax.set_ylabel("Roman-Empire Acc (%)", color="#C0392B")
        if param == "top_m":
            ax_r.set_ylabel("Cora Acc (%)", color="#1F618D")

    custom_handles = [
        plt.Line2D(
            [0],
            [0],
            color="#C0392B",
            marker="o",
            lw=1.6,
            label="Roman-Empire (Heterophilic, Left Axis)",
        ),
        plt.Line2D(
            [0],
            [0],
            color="#1F618D",
            marker="s",
            lw=1.6,
            label="Cora (Homophilic, Right Axis)",
        ),
    ]
    fig.legend(
        handles=custom_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )
    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path)
    fig.savefig(out_path.replace(".pdf", ".png"), dpi=300)
    plt.close(fig)
    print(f"Saved sensitivity figure to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--save_csv", type=str, default="results/sensitivity.csv")
    parser.add_argument("--out_fig", type=str, default="figures/fig3_sensitivity.pdf")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    rows = []

    for ds in ["roman-empire", "cora"]:
        base = get_hparams(ds)
        print(f"\n========== SENSITIVITY: {ds.upper()} ==========")
        for param, values in SWEEP_GRID.items():
            for val in values:
                cfg = dict(alpha=base["alpha"], temp=base["temp"], top_m=base["top_m"])
                cfg[param] = val
                mean, std = eval_config(
                    ds,
                    cfg["alpha"],
                    cfg["temp"],
                    cfg["top_m"],
                    args.epochs,
                    args.num_splits,
                    args.seed,
                    args.cache_dir,
                    device,
                )
                print(f"{param:<6} = {str(val):<5} | {mean:6.2f} ± {std:4.2f}%")
                rows.append(
                    {
                        "dataset": ds,
                        "param": param,
                        "value": val,
                        "mean": mean,
                        "std": std,
                    }
                )

    with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "param", "value", "mean", "std"]
        )
        writer.writeheader()
        writer.writerows(rows)

    plot_sensitivity(rows, args.out_fig)


if __name__ == "__main__":
    main()
