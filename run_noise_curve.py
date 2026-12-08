import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import remove_self_loops, to_undirected

from src.data import get_dataset, get_splits
from src.rpgnn_v2 import RPGNNv2, get_or_build_v2_operators

DEFAULTS = {
    "roman-empire": dict(
        alpha=0.50, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
    ),
    "amazon-ratings": dict(
        alpha=0.50, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
    ),
    "cora": dict(
        alpha=0.15, temp=0.2, top_m=32, hidden=64, dropout=0.6, lr=0.010, wd=5e-4
    ),
}


# ==================== 1. 确定性无向随机噪声边注入 ====================


def inject_random_noise_edges(
    edge_index: torch.Tensor, num_nodes: int, noise_ratio: float, seed: int
) -> torch.Tensor:
    """Convert to undirected self-loop-free graph and add floor(noise_ratio * |E|) random undirected edges."""
    ei, _ = remove_self_loops(to_undirected(edge_index.cpu(), num_nodes=num_nodes))
    if noise_ratio <= 0.0:
        return ei

    mask = ei[0] < ei[1]
    u_orig = ei[0][mask].numpy().astype(np.int64)
    v_orig = ei[1][mask].numpy().astype(np.int64)
    num_undir = len(u_orig)
    num_add = int(round(noise_ratio * num_undir))
    if num_add <= 0:
        return ei

    existing = set((u_orig * num_nodes + v_orig).tolist())
    rng = np.random.default_rng(seed + int(round(noise_ratio * 1000)))
    added_u, added_v = [], []

    while len(added_u) < num_add:
        need = num_add - len(added_u)
        batch = max(need * 2, 1024)
        cand_u = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        cand_v = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        valid = cand_u != cand_v
        cand_u, cand_v = cand_u[valid], cand_v[valid]
        lo = np.minimum(cand_u, cand_v)
        hi = np.maximum(cand_u, cand_v)
        keys = lo * num_nodes + hi
        for a, b, k in zip(lo.tolist(), hi.tolist(), keys.tolist()):
            if k not in existing:
                existing.add(k)
                added_u.append(a)
                added_v.append(b)
                if len(added_u) >= num_add:
                    break

    noise_u = torch.tensor(added_u, dtype=torch.long)
    noise_v = torch.tensor(added_v, dtype=torch.long)
    noise_ei = torch.stack(
        [torch.cat([noise_u, noise_v]), torch.cat([noise_v, noise_u])], dim=0
    )
    return torch.cat([ei, noise_ei], dim=1)


def build_sym_norm_adj(
    edge_index: torch.Tensor, num_nodes: int, add_self_loops: bool, device: str
) -> torch.Tensor:
    """Build symmetric normalized sparse adjacency D^{-1/2} A D^{-1/2}."""
    ei = edge_index.to(device)
    if add_self_loops:
        loop = torch.arange(num_nodes, device=device, dtype=torch.long)
        ei = torch.cat([ei, torch.stack([loop, loop], dim=0)], dim=1)
    row, col = ei[0], ei[1]
    deg = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float32))
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    val = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=device
    ).coalesce()


# ==================== 2. 三个核心外部强基线实现 ====================


class H2GCNLite(nn.Module):
    """Self-loop-free ego + 1-hop + 2-hop decoupled concatenation."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_cls = nn.Linear(hidden * 3, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_no_loop: torch.Tensor) -> torch.Tensor:
        h0 = F.relu(self.lin_in(F.dropout(x, p=self.dropout, training=self.training)))
        h1 = torch.sparse.mm(adj_no_loop, h0)
        h2 = torch.sparse.mm(adj_no_loop, h1)
        z = torch.cat([h0, h1, h2], dim=-1)
        return self.lin_cls(F.dropout(z, p=self.dropout, training=self.training))


class ACMGCNLayer(nn.Module):
    """Adaptive Channel Mixing layer (low-pass, high-pass, identity)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.w_low = nn.Linear(in_dim, out_dim, bias=False)
        self.w_high = nn.Linear(in_dim, out_dim, bias=False)
        self.w_id = nn.Linear(in_dim, out_dim, bias=False)
        self.att_low = nn.Linear(out_dim, 1, bias=False)
        self.att_high = nn.Linear(out_dim, 1, bias=False)
        self.att_id = nn.Linear(out_dim, 1, bias=False)
        self.att_mix = nn.Linear(3, 3, bias=False)

    def forward(self, x: torch.Tensor, adj_loop: torch.Tensor) -> torch.Tensor:
        h_low = torch.sparse.mm(adj_loop, self.w_low(x))
        w_hx = self.w_high(x)
        h_high = w_hx - torch.sparse.mm(adj_loop, w_hx)
        h_id = self.w_id(x)

        a_low = torch.sigmoid(self.att_low(h_low))
        a_high = torch.sigmoid(self.att_high(h_high))
        a_id = torch.sigmoid(self.att_id(h_id))
        alpha = F.softmax(
            self.att_mix(torch.cat([a_low, a_high, a_id], dim=-1)), dim=-1
        )
        return alpha[:, 0:1] * h_low + alpha[:, 1:2] * h_high + alpha[:, 2:3] * h_id


class ACMGCN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.layer1 = ACMGCNLayer(in_dim, hidden)
        self.layer2 = ACMGCNLayer(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_loop: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.layer1(h, adj_loop))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.layer2(h, adj_loop)


class FSGNN(nn.Module):
    """Feature Selection GNN over 7 precomputed hop views (ego + 3-hop w/ and w/o self-loops)."""

    def __init__(
        self, in_dim: int, hidden: int, out_dim: int, num_views: int, dropout: float
    ):
        super().__init__()
        self.projs = nn.ModuleList(
            [nn.Linear(in_dim, hidden) for _ in range(num_views)]
        )
        self.att = nn.Parameter(torch.ones(num_views))
        self.cls = nn.Linear(hidden * num_views, out_dim)
        self.dropout = dropout

    def forward(self, views: list) -> torch.Tensor:
        weights = F.softmax(self.att, dim=0)
        outs = []
        for i, v in enumerate(views):
            h = F.relu(
                self.projs[i](F.dropout(v, p=self.dropout, training=self.training))
            )
            h = F.normalize(h, p=2, dim=-1) * weights[i]
            outs.append(h)
        z = torch.cat(outs, dim=-1)
        return self.cls(F.dropout(z, p=self.dropout, training=self.training))


def precompute_fsgnn_views(
    x: torch.Tensor, adj_no_loop: torch.Tensor, adj_loop: torch.Tensor, hops: int = 3
) -> list:
    views = [x]
    cur_no, cur_self = x, x
    for _ in range(hops):
        cur_no = torch.sparse.mm(adj_no_loop, cur_no)
        cur_self = torch.sparse.mm(adj_loop, cur_self)
        views.extend([cur_no, cur_self])
    return views


# ==================== 3. 统一训练与评估循环 ====================


def train_and_eval(
    forward_fn,
    model: nn.Module,
    y: torch.Tensor,
    tr_m,
    va_m,
    te_m,
    lr: float,
    wd: float,
    epochs: int,
) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_val, best_loss, best_logits = -1.0, float("inf"), None

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = forward_fn()
        loss = F.cross_entropy(out[tr_m], y[tr_m])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = forward_fn()
            v_loss = F.cross_entropy(logits[va_m], y[va_m]).item()
            v_acc = (logits[va_m].argmax(dim=-1) == y[va_m]).float().mean().item()
            if (v_acc, -v_loss) > (best_val, -best_loss):
                best_val, best_loss, best_logits = v_acc, v_loss, logits

    return (best_logits[te_m].argmax(dim=-1) == y[te_m]).float().mean().item() * 100.0


def run_benchmark(
    datasets, noise_ratios, models, epochs, num_splits, seed, cache_dir, device
):
    rows = []
    for ds in datasets:
        hp = DEFAULTS[ds]
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=num_splits, seed=seed)
        x, y = data.x.to(device), data.y.to(device)

        print(f"\n================ NOISE CURVE: {ds.upper()} ================")
        for nr in noise_ratios:
            noisy_ei = inject_random_noise_edges(
                data.edge_index, data.num_nodes, nr, seed
            )
            adj_no = build_sym_norm_adj(
                noisy_ei, data.num_nodes, add_self_loops=False, device=device
            )
            adj_self = build_sym_norm_adj(
                noisy_ei, data.num_nodes, add_self_loops=True, device=device
            )
            fsgnn_views = (
                precompute_fsgnn_views(x, adj_no, adj_self, hops=3)
                if "FSGNN" in models
                else None
            )

            ds_cache_tag = ds if nr == 0.0 else f"{ds}_n{int(round(nr * 100))}"
            scores = {m: [] for m in models}

            for split_id, (tr_mask, va_mask, te_mask) in enumerate(splits):
                tr_m, va_m, te_m = (
                    tr_mask.to(device),
                    va_mask.to(device),
                    te_mask.to(device),
                )

                if "RPGNN" in models:
                    torch.manual_seed(seed + split_id)
                    op_dict = get_or_build_v2_operators(
                        dataset_name=ds_cache_tag,
                        split_id=split_id,
                        edge_index=noisy_ei,
                        x=data.x,
                        y=data.y,
                        tr_mask=tr_mask,
                        num_nodes=data.num_nodes,
                        alpha=hp["alpha"],
                        temp=hp["temp"],
                        top_m=hp["top_m"],
                        zero_diag=True,
                        soft_mode="soft",
                        cache_dir=cache_dir,
                        use_cache=True,
                        device=device,
                        show_progress=False,
                    )
                    ops = [op_dict["odd"], op_dict["even"], op_dict["pur"]]
                    m_rpgnn = RPGNNv2(
                        in_dim,
                        hp["hidden"],
                        out_dim,
                        num_ops=3,
                        dropout=hp["dropout"],
                        use_layernorm=True,
                    ).to(device)
                    scores["RPGNN"].append(
                        train_and_eval(
                            lambda: m_rpgnn(x, ops),
                            m_rpgnn,
                            y,
                            tr_m,
                            va_m,
                            te_m,
                            hp["lr"],
                            hp["wd"],
                            epochs,
                        )
                    )

                if "H2GCN-Lite" in models:
                    torch.manual_seed(seed + split_id)
                    m_h2 = H2GCNLite(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(
                        device
                    )
                    scores["H2GCN-Lite"].append(
                        train_and_eval(
                            lambda: m_h2(x, adj_no),
                            m_h2,
                            y,
                            tr_m,
                            va_m,
                            te_m,
                            hp["lr"],
                            hp["wd"],
                            epochs,
                        )
                    )

                if "ACM-GCN" in models:
                    torch.manual_seed(seed + split_id)
                    m_acm = ACMGCN(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(
                        device
                    )
                    scores["ACM-GCN"].append(
                        train_and_eval(
                            lambda: m_acm(x, adj_self),
                            m_acm,
                            y,
                            tr_m,
                            va_m,
                            te_m,
                            hp["lr"],
                            hp["wd"],
                            epochs,
                        )
                    )

                if "FSGNN" in models:
                    torch.manual_seed(seed + split_id)
                    m_fs = FSGNN(
                        in_dim,
                        hp["hidden"],
                        out_dim,
                        num_views=len(fsgnn_views),
                        dropout=hp["dropout"],
                    ).to(device)
                    scores["FSGNN"].append(
                        train_and_eval(
                            lambda: m_fs(fsgnn_views),
                            m_fs,
                            y,
                            tr_m,
                            va_m,
                            te_m,
                            hp["lr"],
                            hp["wd"],
                            epochs,
                        )
                    )

            print(
                f"Noise {int(round(nr * 100)):2d}% | "
                + " | ".join(
                    f"{m}: {np.mean(scores[m]):5.2f}±{np.std(scores[m]):4.2f}"
                    for m in models
                )
            )
            for m in models:
                rows.append(
                    {
                        "dataset": ds,
                        "noise_ratio": nr,
                        "model": m,
                        "mean": round(float(np.mean(scores[m])), 4),
                        "std": round(float(np.std(scores[m])), 4),
                    }
                )

        # 打印 0% -> 最大噪声衰减幅度汇总
        max_nr = max(noise_ratios)
        print(f"--- Degradation (0% -> {int(round(max_nr * 100))}%) on {ds} ---")
        for m in models:
            v0 = [
                r["mean"]
                for r in rows
                if r["dataset"] == ds and r["model"] == m and r["noise_ratio"] == 0.0
            ][0]
            vm = [
                r["mean"]
                for r in rows
                if r["dataset"] == ds and r["model"] == m and r["noise_ratio"] == max_nr
            ][0]
            print(f"  {m:<12}: {v0:5.2f}% -> {vm:5.2f}%  (Delta = {vm - v0:+.2f} pp)")

    return rows


# ==================== 4. 顶会高清矢量折线图绘制 ====================


def plot_noise_curves(rows, datasets, models, out_path="figures/fig4_noise_curve.pdf"):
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

    styles = {
        "RPGNN": dict(
            label="RPGNN (Ours)",
            color="#C0392B",
            marker="*",
            ms=8.5,
            lw=2.2,
            ls="-",
            zorder=5,
        ),
        "H2GCN-Lite": dict(
            label="H2GCN-Lite",
            color="#1F618D",
            marker="o",
            ms=5.5,
            lw=1.6,
            ls="--",
            zorder=4,
        ),
        "ACM-GCN": dict(
            label="ACM-GCN",
            color="#1E8449",
            marker="s",
            ms=5.2,
            lw=1.6,
            ls="-.",
            zorder=3,
        ),
        "FSGNN": dict(
            label="FSGNN", color="#D68910", marker="^", ms=5.8, lw=1.6, ls=":", zorder=2
        ),
    }
    titles = {
        "roman-empire": "(a) Roman-Empire (Heterophilic)",
        "cora": "(b) Cora (Homophilic)",
        "amazon-ratings": "(c) Amazon-Ratings (Heterophilic)",
    }

    fig, axes = plt.subplots(
        1, len(datasets), figsize=(3.9 * len(datasets), 3.15), dpi=300
    )
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        ax.grid(True, linestyle="--", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for m in models:
            sub = sorted(
                [r for r in rows if r["dataset"] == ds and r["model"] == m],
                key=lambda d: d["noise_ratio"],
            )
            xs = [int(round(r["noise_ratio"] * 100)) for r in sub]
            ys = np.array([r["mean"] for r in sub])
            es = np.array([r["std"] for r in sub])
            st = styles[m]
            ax.plot(
                xs,
                ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                markersize=st["ms"],
                linewidth=st["lw"],
                linestyle=st["ls"],
                zorder=st["zorder"],
            )
            ax.fill_between(
                xs,
                ys - es,
                ys + es,
                color=st["color"],
                alpha=0.11,
                linewidth=0,
                zorder=1,
            )

        ax.set_title(titles.get(ds, ds), pad=7)
        ax.set_xlabel("Random Noise Edge Ratio (%)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_xticks(xs)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=len(models),
        frameon=False,
        fontsize=8.8,
    )
    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_path)
    fig.savefig(out_path.replace(".pdf", ".png"), dpi=300)
    plt.close(fig)
    print(f"\nSaved cross-model noise curve figure to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="roman-empire,cora")
    parser.add_argument("--noise_ratios", type=str, default="0.0,0.1,0.2,0.3,0.4")
    parser.add_argument("--models", type=str, default="RPGNN,H2GCN-Lite,ACM-GCN,FSGNN")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache_v2")
    parser.add_argument(
        "--save_csv", type=str, default="results/noise_curve_models.csv"
    )
    parser.add_argument("--out_fig", type=str, default="figures/fig4_noise_curve.pdf")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    noise_ratios = [float(x.strip()) for x in args.noise_ratios.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    rows = run_benchmark(
        datasets,
        noise_ratios,
        models,
        args.epochs,
        args.num_splits,
        args.seed,
        args.cache_dir,
        device,
    )

    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
    with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "noise_ratio", "model", "mean", "std"]
        )
        writer.writeheader()
        writer.writerows(rows)

    plot_noise_curves(rows, datasets, models, args.out_fig)


if __name__ == "__main__":
    main()
