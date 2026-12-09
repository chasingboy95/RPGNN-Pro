import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_style():
    """Configure NeurIPS / KDD publication-grade typography and Type-42 PDF fonts."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.45,
            "pdf.fonttype": 42,  # TrueType embedding (avoids Type-3 font rejection)
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def _load_efficiency_mem(csv_path="results/efficiency_10models.csv"):
    """Load peak GPU memory (MB) keyed by (dataset, model) from efficiency CSV."""
    mem_map = {}
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            mem_map[(row["dataset"].strip(), row["model"].strip())] = float(
                row["peak_mem_mb"]
            )
    return mem_map


def _compute_pareto_frontier(xy_points):
    """Return non-dominated points for minimizing x (memory) and maximizing y (accuracy)."""
    frontier = []
    best_y = -float("inf")
    for x, y in sorted(xy_points, key=lambda p: (p[0], -p[1])):
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def plot_pareto_efficiency(
    out_dir="figures", efficiency_csv="results/efficiency_10models.csv"
):
    """Figure 1: Accuracy vs. Peak GPU Memory Pareto scatter on large modern heterophilic graphs."""
    os.makedirs(out_dir, exist_ok=True)
    mem_map = _load_efficiency_mem(efficiency_csv)

    panels = [
        {
            "dataset": "roman-empire",
            "title": "(a) Roman-Empire (22.7k nodes)",
            "h2gcn_acc": 78.27,
            "h2gcn_offset": -0.45,
            "h2gcn_va": "top",
            "ylim": (58.0, 85.2),
            "xlim": (120, 950),
            "better_xy": (145, 83.9),
            "better_txt": (225, 82.2),
            "points": [
                # (csv_model, display_name, acc, color, marker, size, (dx, dy), ha)
                ("ParityGNN", "ParityGNN (Ours)", 80.11, "#C0392B", "*", 220, (24, 1.9), "left"),
                ("ACM-GCN", "ACM-GCN", 78.25, "#1F618D", "o", 75, (14, -2.3), "left"),
                ("FSGNN", "FSGNN", 70.80, "#2E86C1", "s", 70, (-16, 1.5), "right"),
                ("GloGNN", "GloGNN", 61.85, "#7F8C8D", "^", 75, (18, 0.2), "left"),
            ],
        },
        {
            "dataset": "amazon-ratings",
            "title": "(b) Amazon-Ratings (24.5k nodes)",
            "h2gcn_acc": 44.10,
            "h2gcn_offset": 0.14,
            "h2gcn_va": "bottom",
            "ylim": (43.0, 52.6),
            "xlim": (120, 990),
            "better_xy": (145, 52.0),
            "better_txt": (225, 51.3),
            "points": [
                ("ParityGNN", "ParityGNN (Ours)", 50.18, "#C0392B", "*", 220, (-22, 0.95), "right"),
                ("GloGNN", "GloGNN", 49.38, "#7F8C8D", "^", 75, (20, -0.65), "left"),
                ("FSGNN", "FSGNN", 47.54, "#2E86C1", "s", 70, (-18, 0.45), "right"),
                ("ACM-GCN", "ACM-GCN", 44.81, "#1F618D", "o", 75, (20, 0.45), "left"),
            ],
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05), dpi=300)

    for ax, cfg in zip(axes, panels):
        ds = cfg["dataset"]
        resolved_points = [
            (name, mem_map[(ds, csv_model)], acc, color, marker, size, offset, ha)
            for csv_model, name, acc, color, marker, size, offset, ha in cfg["points"]
        ]
        pareto_xy = _compute_pareto_frontier(
            [(mem, acc) for _, mem, acc, *_ in resolved_points]
        )

        ax.grid(True, linestyle="--", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Compact Pareto direction indicator in top-left corner
        ax.annotate(
            "Better",
            xy=cfg["better_xy"],
            xytext=cfg["better_txt"],
            fontsize=7.6,
            fontstyle="italic",
            color="#34495E",
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color="#34495E", lw=0.9),
        )

        # H2GCN-Lite accuracy reference line
        ax.axhline(
            cfg["h2gcn_acc"],
            color="#D68910",
            linestyle=":",
            linewidth=1.25,
            zorder=1,
        )
        ax.text(
            cfg["xlim"][1] - 12,
            cfg["h2gcn_acc"] + cfg["h2gcn_offset"],
            f"H2GCN-Lite ({cfg['h2gcn_acc']:.2f}%)",
            fontsize=7.6,
            color="#B9770E",
            ha="right",
            va=cfg["h2gcn_va"],
        )

        # Pareto frontier curve
        px, py = zip(*pareto_xy)
        ax.plot(
            px,
            py,
            color="#C0392B",
            linestyle="--",
            linewidth=1.15,
            alpha=0.65,
            zorder=2,
        )

        # Scatter points & clean non-overlapping labels
        for name, mem, acc, color, marker, size, (dx, dy), ha in resolved_points:
            is_ours = "ParityGNN" in name
            edge = "#7B241C" if is_ours else "white"
            lw = 0.8 if is_ours else 0.6
            ax.scatter(
                mem,
                acc,
                s=size,
                c=color,
                marker=marker,
                edgecolors=edge,
                linewidths=lw,
                zorder=4 if is_ours else 3,
            )
            txt = (
                f"{name}\n({acc:.2f}%, {mem:.0f} MB)"
                if is_ours
                else f"{name} ({acc:.2f}%)"
            )
            ax.annotate(
                txt,
                xy=(mem, acc),
                xytext=(mem + dx, acc + dy),
                fontsize=7.8 if is_ours else 7.6,
                fontweight="bold" if is_ours else "normal",
                color="#922B21" if is_ours else "#2C3E50",
                ha=ha,
                va="center",
            )

        ax.set_title(cfg["title"], pad=8)
        ax.set_xlabel("Peak GPU Memory (MB)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_xlim(*cfg["xlim"])
        ax.set_ylim(*cfg["ylim"])

    fig.tight_layout(w_pad=1.8)
    fig.savefig(os.path.join(out_dir, "fig1_pareto_efficiency.pdf"))
    fig.savefig(os.path.join(out_dir, "fig1_pareto_efficiency.png"), dpi=300)
    plt.close(fig)


def plot_ablation_gains(out_dir="figures"):
    """Figure 2: Component ablation net gains (Full - Variant, pp) on Clean and 40% Noise graphs."""
    os.makedirs(out_dir, exist_ok=True)

    # Exact raw values from results/v2_ablation.csv
    clean = {
        "full": {
            "Roman": 80.1677,
            "Amazon": 50.3658,
            "Minesw": 89.4910,
            "Cornell": 74.8649,
        },
        "no_parity": {
            "Roman": 78.1927,
            "Amazon": 49.8742,
            "Minesw": 83.7774,
            "Cornell": 73.5135,
        },
        "no_ln": {
            "Roman": 77.8274,
            "Amazon": 45.1347,
            "Minesw": 88.9393,
            "Cornell": 71.3514,
        },
        "no_pur": {
            "Roman": 79.9735,
            "Amazon": 50.1127,
            "Minesw": 89.5298,
            "Cornell": 73.5135,
        },
        "no_zd": {
            "Roman": 79.1387,
            "Amazon": 50.3413,
            "Minesw": 89.4709,
            "Cornell": 75.6757,
        },
    }
    for v in clean.values():
        v["HetAvg"] = float(
            np.mean([v["Roman"], v["Amazon"], v["Minesw"], v["Cornell"]])
        )

    noise40 = {
        "full": {"Roman": 76.3925, "Amazon": 47.8932, "Cora": 84.8175},
        "no_parity": {"Roman": 75.3495, "Amazon": 47.5927, "Cora": 84.7993},
        "no_pur": {"Roman": 76.1013, "Amazon": 48.0353, "Cora": 84.0146},
        "random_soft": {"Roman": 76.0589, "Amazon": 47.5159, "Cora": 83.7774},
    }
    for v in noise40.values():
        v["Avg"] = float(np.mean([v["Roman"], v["Amazon"], v["Cora"]]))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 3.35), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # --- Panel (a): Clean Heterophilic Graphs ---
    ds_clean = ["Roman", "Amazon", "Minesw", "HetAvg"]
    ds_clean_labels = [
        "Roman-\nEmpire",
        "Amazon-\nRatings",
        "Minesw.\n(AUC)",
        "Het. Avg\n(4 graphs)",
    ]
    comps_clean = [
        ("no_parity", "+ Parity Decoupling", "#1F618D"),
        ("no_ln", "+ Channel LayerNorm", "#C0392B"),
        ("no_zd", "+ Zero-Diag", "#D68910"),
        ("no_pur", "+ Soft-Purified RWR", "#1E8449"),
    ]
    x1 = np.arange(len(ds_clean))
    w1 = 0.19
    ax1.grid(True, axis="y", linestyle="--", zorder=0)
    ax1.axhline(0, color="#2C3E50", linewidth=0.8, zorder=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i, (key, label, color) in enumerate(comps_clean):
        vals = [clean["full"][d] - clean[key][d] for d in ds_clean]
        offset = (i - 1.5) * w1
        bars = ax1.bar(
            x1 + offset,
            vals,
            width=w1,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            if abs(val) >= 0.15:
                y_pos = val + 0.14 if val >= 0 else val - 0.14
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    f"{val:+.2f}",
                    ha="center",
                    va="bottom" if val >= 0 else "top",
                    fontsize=6.5,
                    color="#2C3E50",
                    rotation=90,
                )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(ds_clean_labels)
    ax1.set_ylabel("Net Gain of Full over Ablation (pp)")
    ax1.set_title("(a) Clean Heterophilic Benchmarks", pad=30)
    ax1.set_ylim(-0.45, 7.1)
    ax1.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.4,
        fontsize=7.3,
    )

    # --- Panel (b): 40% Random Noise Graphs ---
    ds_noise = ["Roman", "Amazon", "Cora", "Avg"]
    ds_noise_labels = [
        "Roman-\nEmpire",
        "Amazon-\nRatings",
        "Cora",
        "Noise Avg\n(3 graphs)",
    ]
    comps_noise = [
        ("no_parity", "vs. w/o Parity", "#1F618D"),
        ("no_pur", "vs. w/o Soft-Pur", "#1E8449"),
        ("random_soft", "vs. Random Soft", "#7D3C98"),
    ]
    x2 = np.arange(len(ds_noise))
    w2 = 0.24
    ax2.grid(True, axis="y", linestyle="--", zorder=0)
    ax2.axhline(0, color="#2C3E50", linewidth=0.8, zorder=2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for i, (key, label, color) in enumerate(comps_noise):
        vals = [noise40["full"][d] - noise40[key][d] for d in ds_noise]
        offset = (i - 1.0) * w2
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=w2,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            y_pos = val + 0.035 if val >= 0 else val - 0.035
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:+.2f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=6.5,
                color="#2C3E50",
                rotation=90 if val >= 0 else 0,
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_noise_labels)
    ax2.set_ylabel("Net Gain of Full under 40% Noise (pp)")
    ax2.set_title("(b) 40% Random Noise Edges", pad=30)
    ax2.set_ylim(-0.32, 1.38)
    ax2.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.4,
        fontsize=7.3,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(out_dir, "fig2_ablation_gains.pdf"))
    fig.savefig(os.path.join(out_dir, "fig2_ablation_gains.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    configure_style()
    plot_pareto_efficiency("figures", "results/efficiency_10models.csv")
    plot_ablation_gains("figures")
    print(
        "Saved figures/fig1_pareto_efficiency.pdf and figures/fig2_ablation_gains.pdf"
    )
