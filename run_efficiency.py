import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import remove_self_loops, to_undirected

from src.data import get_dataset, get_splits
from src.paritygnn_v2 import ParityGNNv2, get_or_build_v2_operators

DEFAULTS = {
    "roman-empire": dict(
        alpha=0.50, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
    ),
    "amazon-ratings": dict(
        alpha=0.50, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
    ),
    "minesweeper": dict(
        alpha=0.50, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
    ),
    "tolokers": dict(
        alpha=0.50, temp=0.2, top_m=32, hidden=128, dropout=0.3, lr=0.005, wd=5e-4
    ),
    "cora": dict(
        alpha=0.15, temp=0.2, top_m=32, hidden=64, dropout=0.6, lr=0.010, wd=5e-4
    ),
}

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
    "ParityGNN",
]


def sync_device(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def reset_mem_stats(device: str):
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_mem_mb(device: str) -> float:
    if not device.startswith("cuda"):
        return 0.0
    sync_device(device)
    return round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==================== 稀疏算子与基线模型定义 ====================


def build_norm_adj(
    edge_index: torch.Tensor,
    num_nodes: int,
    add_loops: bool,
    norm_mode: str,
    device: str,
) -> torch.Tensor:
    ei, _ = remove_self_loops(to_undirected(edge_index.cpu(), num_nodes=num_nodes))
    ei = ei.to(device)
    if add_loops:
        idx = torch.arange(num_nodes, device=device, dtype=torch.long)
        ei = torch.cat([ei, torch.stack([idx, idx], dim=0)], dim=1)
    row, col = ei[0], ei[1]
    deg = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float32))

    if norm_mode == "rw":
        val = deg.clamp(min=1.0).pow(-1.0)[row]
    else:
        d_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
        val = d_inv_sqrt[row] * d_inv_sqrt[col]
    return torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=device
    ).coalesce()


class MLPNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x):
        h = F.relu(self.fc1(F.dropout(x, p=self.dropout, training=self.training)))
        return self.fc2(F.dropout(h, p=self.dropout, training=self.training))


class GCNNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, adj):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.fc1(torch.sparse.mm(adj, h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.fc2(torch.sparse.mm(adj, h))


class SparseGATLayer(nn.Module):
    """Edge-wise sparse attention layer compatible with large sparse graphs."""

    def __init__(self, in_dim, out_dim, heads=4, dropout=0.6, alpha=0.2):
        super().__init__()
        self.heads = heads
        self.out_per_head = max(out_dim // heads, 1)
        self.lin = nn.Linear(in_dim, self.heads * self.out_per_head, bias=False)
        self.att_src = nn.Parameter(torch.Tensor(1, self.heads, self.out_per_head))
        self.att_dst = nn.Parameter(torch.Tensor(1, self.heads, self.out_per_head))
        self.leaky_relu = nn.LeakyReLU(alpha)
        self.feat_drop = dropout
        self.attn_drop = dropout
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, edge_index, num_nodes):
        x_d = F.dropout(x, p=self.feat_drop, training=self.training)
        h = self.lin(x_d).view(num_nodes, self.heads, self.out_per_head)
        src, dst = edge_index[0], edge_index[1]
        e = self.leaky_relu(
            (h[src] * self.att_src).sum(dim=-1) + (h[dst] * self.att_dst).sum(dim=-1)
        )

        # Segment-wise max-subtraction softmax over destination nodes
        e_max = torch.full(
            (num_nodes, self.heads), -1e9, device=x.device, dtype=e.dtype
        )
        e_max.scatter_reduce_(
            0, dst.unsqueeze(-1).expand_as(e), e, reduce="amax", include_self=True
        )
        exp_e = torch.exp(e - e_max[dst])
        denom = torch.zeros((num_nodes, self.heads), device=x.device, dtype=e.dtype)
        denom.scatter_add_(0, dst.unsqueeze(-1).expand_as(exp_e), exp_e)
        alpha = exp_e / denom[dst].clamp(min=1e-12)
        alpha = F.dropout(alpha, p=self.attn_drop, training=self.training)

        msg = h[src] * alpha.unsqueeze(-1)
        out = torch.zeros(
            (num_nodes, self.heads, self.out_per_head), device=x.device, dtype=h.dtype
        )
        out.index_add_(0, dst, msg)
        return out.reshape(num_nodes, -1)


class GATNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.gat1 = SparseGATLayer(in_dim, hidden, heads=4, dropout=dropout)
        self.gat2 = SparseGATLayer(hidden, out_dim, heads=1, dropout=dropout)

    def forward(self, x, ei_loops, num_nodes):
        h = F.elu(self.gat1(x, ei_loops, num_nodes))
        return self.gat2(h, ei_loops, num_nodes)


class FAGCNNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout, hops=4, eps=0.3):
        super().__init__()
        self.hops = hops
        self.eps = eps
        self.dropout = dropout
        self.fc1 = nn.Linear(in_dim, hidden)
        self.gate = nn.Linear(hidden * 2, 1, bias=False)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x, adj, edge_index):
        h0 = F.relu(self.fc1(F.dropout(x, p=self.dropout, training=self.training)))
        h = h0
        src, dst = edge_index[0], edge_index[1]
        deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        norm = deg.clamp(min=1.0).pow(-0.5)

        for _ in range(self.hops):
            g = torch.tanh(self.gate(torch.cat([h[src], h[dst]], dim=-1))).squeeze(-1)
            w = g * norm[src] * norm[dst]
            sp_g = torch.sparse_coo_tensor(
                edge_index, w, (x.size(0), x.size(0)), device=x.device
            ).coalesce()
            h = self.eps * h0 + torch.sparse.mm(sp_g, h)

        return self.fc2(F.dropout(h, p=self.dropout, training=self.training))


class GPRGNNNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout, hops=10, alpha=0.5):
        super().__init__()
        self.hops = hops
        self.dropout = dropout
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        init_w = alpha * (1.0 - alpha) ** torch.arange(hops + 1, dtype=torch.float32)
        init_w = init_w / init_w.sum()
        self.prop_weights = nn.Parameter(init_w)

    def forward(self, x, adj):
        h = F.relu(self.fc1(F.dropout(x, p=self.dropout, training=self.training)))
        out = self.prop_weights[0] * h
        cur = h
        for k in range(1, self.hops + 1):
            cur = torch.sparse.mm(adj, cur)
            out = out + self.prop_weights[k] * cur
        return self.fc2(F.dropout(out, p=self.dropout, training=self.training))


class H2GCNLiteNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_cls = nn.Linear(hidden * 3, out_dim)
        self.dropout = dropout

    def forward(self, x, adj_no_loop):
        h0 = F.relu(self.fc_in(F.dropout(x, p=self.dropout, training=self.training)))
        h1 = torch.sparse.mm(adj_no_loop, h0)
        h2 = torch.sparse.mm(adj_no_loop, h1)
        z = torch.cat([h0, h1, h2], dim=-1)
        return self.fc_cls(F.dropout(z, p=self.dropout, training=self.training))


class FSGNNNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, num_views, dropout):
        super().__init__()
        self.projs = nn.ModuleList(
            [nn.Linear(in_dim, hidden) for _ in range(num_views)]
        )
        self.att = nn.Parameter(torch.ones(num_views))
        self.cls = nn.Linear(hidden * num_views, out_dim)
        self.dropout = dropout

    def forward(self, views):
        w = F.softmax(self.att, dim=0)
        outs = [
            F.normalize(
                F.relu(
                    self.projs[i](F.dropout(v, p=self.dropout, training=self.training))
                ),
                p=2,
                dim=-1,
            )
            * w[i]
            for i, v in enumerate(views)
        ]
        return self.cls(
            F.dropout(torch.cat(outs, dim=-1), p=self.dropout, training=self.training)
        )


class ACMLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.w_l = nn.Linear(in_dim, out_dim, bias=False)
        self.w_h = nn.Linear(in_dim, out_dim, bias=False)
        self.w_i = nn.Linear(in_dim, out_dim, bias=False)
        self.a_l = nn.Linear(out_dim, 1, bias=False)
        self.a_h = nn.Linear(out_dim, 1, bias=False)
        self.a_i = nn.Linear(out_dim, 1, bias=False)
        self.mix = nn.Linear(3, 3, bias=False)

    def forward(self, x, adj_loop):
        hl = torch.sparse.mm(adj_loop, self.w_l(x))
        wh = self.w_h(x)
        hh = wh - torch.sparse.mm(adj_loop, wh)
        hi = self.w_i(x)
        gates = F.softmax(
            self.mix(
                torch.cat(
                    [
                        torch.sigmoid(self.a_l(hl)),
                        torch.sigmoid(self.a_h(hh)),
                        torch.sigmoid(self.a_i(hi)),
                    ],
                    dim=-1,
                )
            ),
            dim=-1,
        )
        return gates[:, 0:1] * hl + gates[:, 1:2] * hh + gates[:, 2:3] * hi


class ACMGCNNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.l1 = ACMLayer(in_dim, hidden)
        self.l2 = ACMLayer(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, adj_loop):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.l1(h, adj_loop))
        return self.l2(F.dropout(h, p=self.dropout, training=self.training), adj_loop)


class GloGNNNet(nn.Module):
    """Scalable GloGNN using low-rank / Woodbury-style linear projection (O(nd^2) memory)."""

    def __init__(
        self, in_dim, hidden, out_dim, dropout, alpha=0.5, beta=1.0, gamma=1.0, hops=2
    ):
        super().__init__()
        self.hops = hops
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.dropout = dropout
        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_sim = nn.Linear(hidden, hidden, bias=False)
        self.fc_out = nn.Linear(hidden * 2, out_dim)

    def forward(self, x, adj_no_loop):
        x0 = F.relu(self.fc_in(F.dropout(x, p=self.dropout, training=self.training)))
        h_loc = x0
        for _ in range(self.hops):
            h_loc = torch.sparse.mm(adj_no_loop, h_loc)

        # Global affinity context via normalized feature subspace projection
        q = F.normalize(self.fc_sim(x0), p=2, dim=-1)
        k = F.normalize(self.fc_sim(h_loc), p=2, dim=-1)
        global_ctx = (q @ (k.t() @ h_loc)) / max(x0.size(0), 1)
        z = (1.0 - self.alpha) * h_loc + self.alpha * (
            self.beta * x0 + self.gamma * global_ctx
        )
        feat = torch.cat([h_loc, z], dim=-1)
        return self.fc_out(F.dropout(feat, p=self.dropout, training=self.training))


# ==================== 单模型计时与峰值显存测量 ====================


def measure_single_model(
    model_name,
    data,
    tr_mask,
    va_mask,
    in_dim,
    out_dim,
    hp,
    epochs,
    seed,
    cache_dir,
    device,
):
    n = data.num_nodes
    x = data.x.to(device)
    y = data.y.to(device)
    tr_m = tr_mask.to(device)
    va_m = va_mask.to(device)

    torch.manual_seed(seed)
    reset_mem_stats(device)
    sync_device(device)
    t0 = time.perf_counter()

    # 1. 算子 / 图预处理阶段（冷缓存）
    prep_inputs = None
    if model_name == "MLP":
        prep_inputs = ()
    elif model_name in ("GCN", "GPR-GNN"):
        adj_loop = build_norm_adj(
            data.edge_index, n, add_loops=True, norm_mode="sym", device=device
        )
        prep_inputs = (adj_loop,)
    elif model_name == "GAT":
        ei_undir, _ = remove_self_loops(
            to_undirected(data.edge_index.cpu(), num_nodes=n)
        )
        idx = torch.arange(n, dtype=torch.long)
        ei_loops = torch.cat([ei_undir, torch.stack([idx, idx], dim=0)], dim=1).to(
            device
        )
        prep_inputs = (ei_loops,)
    elif model_name == "FAGCN":
        adj_loop = build_norm_adj(
            data.edge_index, n, add_loops=True, norm_mode="sym", device=device
        )
        prep_inputs = (adj_loop, adj_loop._indices())
    elif model_name in ("H2GCN-Lite", "GloGNN"):
        adj_no = build_norm_adj(
            data.edge_index, n, add_loops=False, norm_mode="sym", device=device
        )
        prep_inputs = (adj_no,)
    elif model_name == "ACM-GCN":
        adj_loop = build_norm_adj(
            data.edge_index, n, add_loops=True, norm_mode="sym", device=device
        )
        prep_inputs = (adj_loop,)
    elif model_name == "FSGNN":
        adj_no = build_norm_adj(
            data.edge_index, n, add_loops=False, norm_mode="sym", device=device
        )
        adj_loop = build_norm_adj(
            data.edge_index, n, add_loops=True, norm_mode="sym", device=device
        )
        views = [x]
        c_no, c_lp = x, x
        for _ in range(3):
            c_no = torch.sparse.mm(adj_no, c_no)
            c_lp = torch.sparse.mm(adj_loop, c_lp)
            views.extend([c_no, c_lp])
        prep_inputs = (views,)
    elif model_name == "ParityGNN":
        op_dict = get_or_build_v2_operators(
            dataset_name=data._ds_name,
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
            cache_dir=cache_dir,
            use_cache=False,  # 实测完整冷缓存算子构建耗时
            device=device,
            show_progress=False,
        )
        prep_inputs = ([op_dict["odd"], op_dict["even"], op_dict["pur"]],)

    sync_device(device)
    prep_cold_s = time.perf_counter() - t0

    # 热缓存读取耗时（仅 ParityGNN 有磁盘算子缓存，其余为内存张量读取）
    sync_device(device)
    t_hot = time.perf_counter()
    if model_name == "ParityGNN":
        op_dict_hot = get_or_build_v2_operators(
            dataset_name=data._ds_name,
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
            cache_dir=cache_dir,
            use_cache=True,
            device=device,
            show_progress=False,
        )
        prep_inputs = ([op_dict_hot["odd"], op_dict_hot["even"], op_dict_hot["pur"]],)
    sync_device(device)
    prep_cached_s = time.perf_counter() - t_hot

    # 2. 构建模型与训练阶段计时
    if model_name == "MLP":
        model = MLPNet(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(device)
        fwd = lambda: model(x)
    elif model_name == "GCN":
        model = GCNNet(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(device)
        fwd = lambda: model(x, prep_inputs[0])
    elif model_name == "GAT":
        model = GATNet(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(device)
        fwd = lambda: model(x, prep_inputs[0], n)
    elif model_name == "FAGCN":
        model = FAGCNNet(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(device)
        fwd = lambda: model(x, prep_inputs[0], prep_inputs[1])
    elif model_name == "GPR-GNN":
        model = GPRGNNNet(
            in_dim, hp["hidden"], out_dim, hp["dropout"], alpha=hp["alpha"]
        ).to(device)
        fwd = lambda: model(x, prep_inputs[0])
    elif model_name == "H2GCN-Lite":
        model = H2GCNLiteNet(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(device)
        fwd = lambda: model(x, prep_inputs[0])
    elif model_name == "FSGNN":
        model = FSGNNNet(
            in_dim,
            hp["hidden"],
            out_dim,
            num_views=len(prep_inputs[0]),
            dropout=hp["dropout"],
        ).to(device)
        fwd = lambda: model(prep_inputs[0])
    elif model_name == "ACM-GCN":
        model = ACMGCNNet(in_dim, hp["hidden"], out_dim, hp["dropout"]).to(device)
        fwd = lambda: model(x, prep_inputs[0])
    elif model_name == "GloGNN":
        model = GloGNNNet(
            in_dim, hp["hidden"], out_dim, hp["dropout"], alpha=hp["alpha"]
        ).to(device)
        fwd = lambda: model(x, prep_inputs[0])
    elif model_name == "ParityGNN":
        model = ParityGNNv2(
            in_dim,
            hp["hidden"],
            out_dim,
            num_ops=3,
            dropout=hp["dropout"],
            use_layernorm=True,
        ).to(device)
        fwd = lambda: model(x, prep_inputs[0])
    else:
        raise ValueError(f"Unknown model: {model_name}")

    params_count = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])

    # Warmup 5 epochs to stabilize CUDA kernels
    for _ in range(min(5, epochs)):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(fwd()[tr_m], y[tr_m])
        loss.backward()
        opt.step()

    sync_device(device)
    t_train = time.perf_counter()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = fwd()
        loss = F.cross_entropy(out[tr_m], y[tr_m])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="roman-empire,amazon-ratings")
    parser.add_argument("--models", type=str, default=",".join(ALL_MODELS))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default="./cache_v2")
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
        hp = DEFAULTS[ds]
        data, in_dim, out_dim = get_dataset(ds)
        data._ds_name = ds
        splits = (
            get_splits(data, num_splits=args.num_splits, seed=seed)
            if False
            else get_splits(data, num_splits=args.num_splits, seed=args.seed)
        )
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
