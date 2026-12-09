import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data import get_dataset, get_splits
from src.paritygnn_v2 import ParityGNNv2, get_or_build_v2_operators

DEFAULTS = {
    "roman-empire": dict(
        alpha=0.5, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
    ),
    "cora": dict(
        alpha=0.15, temp=0.2, top_m=32, hidden=64, dropout=0.6, lr=0.01, wd=5e-4
    ),
}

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
    hp = DEFAULTS[ds]
    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=num_splits, seed=seed)
    x, y = data.x.to(device), data.y.to(device)

    scores = []
    for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
        torch.manual_seed(seed + split_id)
        op_dict = get_or_build_v2_operators(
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

        model = ParityGNNv2(
            in_dim,
            hp["hidden"],
            out_dim,
            num_ops=len(ops),
            dropout=hp["dropout"],
            use_layernorm=True,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])

        best_val, best_loss, best_logits = -1.0, float("inf"), None
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            out = model(x, ops)
            loss = F.cross_entropy(out[tr_m], y[tr_m])
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                logits = model(x, ops)
                v_loss = F.cross_entropy(logits[va_m], y[va_m]).item()
                v_acc = (logits[va_m].argmax(dim=-1) == y[va_m]).float().mean().item()
                if (v_acc, -v_loss) > (best_val, -best_loss):
                    best_val, best_loss, best_logits = v_acc, v_loss, logits

        te_acc = (
            best_logits[te_m].argmax(dim=-1) == y[te_m]
        ).float().mean().item() * 100.0
        scores.append(te_acc)

    return round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4)


def plot_sensitivity(rows, out_path="figures/fig3_sensitivity.pdf"):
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

        lines = []
        for ds, (label, color, marker) in ds_styles.items():
            sub = [r for r in rows if r["dataset"] == ds and r["param"] == param]
            xs = [str(r["value"]) for r in sub]
            ys = [r["mean"] for r in sub]
            es = [r["std"] for r in sub]
            target_ax = ax if ds == "roman-empire" else ax_r
            ln = target_ax.errorbar(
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
            lines.append(ln)
            target_ax.tick_params(axis="y", colors=color, labelsize=8.2)

        ax.set_title(title, pad=6)
        ax.set_xlabel(xlabel)
        if param == "alpha":
            ax.set_ylabel("Roman-Empire Acc (%)", color="#C0392B")
        if param == "top_m":
            ax_r.set_ylabel("Cora Acc (%)", color="#1F618D")

    handles1, labels1 = axes[0].get_legend_handles_labels()
    handles2, labels2 = (
        axes[0].right_ax.get_legend_handles_labels()
        if hasattr(axes[0], "right_ax")
        else ([], [])
    )
    # Collect legend cleanly from both datasets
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache_v2")
    parser.add_argument("--save_csv", type=str, default="results/sensitivity.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    rows = []

    for ds in ["roman-empire", "cora"]:
        base = DEFAULTS[ds]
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

    plot_sensitivity(rows, "figures/fig3_sensitivity.pdf")


if __name__ == "__main__":
    main()
