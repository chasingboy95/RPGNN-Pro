import argparse
import csv
import math
import os
import random
import time

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import HeterophilousGraphDataset, Planetoid
from torch_geometric.utils import (
    add_self_loops,
    coalesce,
    degree,
    remove_self_loops,
    to_undirected,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 若改名（如 ParityGNN），只需修改此处即可同步更新 CSV 与 Figure 3 图例
OUR_MODEL_NAME = "ParityGNN"


# ==================== 1. 基础工具与图预处理 ====================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def to_clean_undirected(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """转为严格无向、无自环、无重复边的 edge_index。"""
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    return edge_index


def inject_random_noise_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    noise_ratio: float,
    seed: int = 42,
) -> torch.Tensor:
    """
    在无向无自环图上均匀采样 p * |E| 条不重复的非相邻无向噪声边。
    每档噪声固定使用 seed=42（p=0.4 时 RNG 种子为 42 + 400），10 折共享同一张扰动图。
    """
    if noise_ratio <= 0.0:
        return edge_index

    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    mask = src < dst
    u_exist = src[mask]
    v_exist = dst[mask]

    num_noise = int(round(noise_ratio * len(u_exist)))
    if num_noise <= 0:
        return edge_index

    existing_codes = set(
        (u_exist.astype(np.int64) * num_nodes + v_exist.astype(np.int64)).tolist()
    )
    rng = np.random.default_rng(seed + int(round(noise_ratio * 1000)))

    added_u, added_v = [], []
    added_codes = set()
    batch_size = max(num_noise * 2, 1024)

    while len(added_u) < num_noise:
        cand_u = rng.integers(0, num_nodes, size=batch_size, dtype=np.int64)
        cand_v = rng.integers(0, num_nodes, size=batch_size, dtype=np.int64)
        valid = cand_u != cand_v
        cand_u, cand_v = cand_u[valid], cand_v[valid]

        lo = np.minimum(cand_u, cand_v)
        hi = np.maximum(cand_u, cand_v)
        codes = lo * num_nodes + hi

        for u, v, c in zip(lo.tolist(), hi.tolist(), codes.tolist()):
            if c not in existing_codes and c not in added_codes:
                added_codes.add(c)
                added_u.append(u)
                added_v.append(v)
                if len(added_u) == num_noise:
                    break

    noise_u = torch.tensor(added_u, dtype=torch.long, device=edge_index.device)
    noise_v = torch.tensor(added_v, dtype=torch.long, device=edge_index.device)
    noise_edges = torch.stack(
        [torch.cat([noise_u, noise_v]), torch.cat([noise_v, noise_u])], dim=0
    )
    noisy_edge_index = torch.cat([edge_index, noise_edges], dim=1)
    return coalesce(noisy_edge_index, num_nodes=num_nodes)


def generate_splits(data, num_splits: int = 10, seed: int = 42):
    """
    Roman-Empire 使用 PyG 官方 10 折划分；
    Cora 使用单个 torch.Generator().manual_seed(42) 顺序采样 + int(...) 向下取整，
    与主库 src/data.py 的 generate_splits 协议对齐。
    """
    if data.train_mask.dim() == 2 and data.train_mask.size(1) >= num_splits:
        return [
            (
                data.train_mask[:, s].bool(),
                data.val_mask[:, s].bool(),
                data.test_mask[:, s].bool(),
            )
            for s in range(num_splits)
        ]

    g = torch.Generator().manual_seed(seed)
    n = data.num_nodes
    y = data.y.cpu()
    classes = torch.unique(y)

    splits = []
    for _ in range(num_splits):
        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        for c in classes:
            idx = (y == c).nonzero(as_tuple=False).view(-1)
            perm = idx[torch.randperm(idx.size(0), generator=g)]
            n_tr = int(0.48 * idx.size(0))
            n_va = int(0.32 * idx.size(0))
            train_mask[perm[:n_tr]] = True
            val_mask[perm[n_tr : n_tr + n_va]] = True
            test_mask[perm[n_tr + n_va :]] = True
        splits.append((train_mask, val_mask, test_mask))

    return splits


def build_sym_norm_adj(
    edge_index: torch.Tensor, num_nodes: int, self_loops: bool = False
) -> torch.Tensor:
    """构建对称归一化稀疏邻接矩阵 D^{-1/2} A D^{-1/2}。"""
    if self_loops:
        ei, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    else:
        ei = edge_index
    row, col = ei[0], ei[1]
    deg = degree(row, num_nodes=num_nodes, dtype=torch.float32)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    vals = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return torch.sparse_coo_tensor(
        ei, vals, (num_nodes, num_nodes), device=edge_index.device
    ).coalesce()


def build_row_stochastic_T(
    edge_index: torch.Tensor,
    num_nodes: int,
    edge_weight: torch.Tensor = None,
) -> torch.Tensor:
    """
    构建行随机转移矩阵 P 的转置 P^T（用于分块列迭代 R^{(t)} = P^T R^{(t-1)}，
    使 R^{(t)} 的每一列严格对应 P^t 的每一行）。
    """
    row, col = edge_index[0], edge_index[1]
    if edge_weight is None:
        w = torch.ones(row.size(0), device=edge_index.device, dtype=torch.float32)
    else:
        w = edge_weight.float()

    row_sum = torch.zeros(num_nodes, device=edge_index.device, dtype=torch.float32)
    row_sum.index_add_(0, row, w)
    norm_w = torch.where(
        row_sum[row] > 1e-12, w / (row_sum[row] + 1e-12), torch.zeros_like(w)
    )

    indices_T = torch.stack([col, row], dim=0)
    return torch.sparse_coo_tensor(
        indices_T, norm_w, (num_nodes, num_nodes), device=edge_index.device
    ).coalesce()


def _extract_topm_zerodiag_sparse(
    rows_chunks: list,
    cols_chunks: list,
    vals_chunks: list,
    num_nodes: int,
    device: torch.device,
) -> torch.Tensor:
    rows = torch.cat(rows_chunks, dim=0)
    cols = torch.cat(cols_chunks, dim=0)
    vals = torch.cat(vals_chunks, dim=0)
    indices = torch.stack([rows, cols], dim=0)
    return torch.sparse_coo_tensor(
        indices, vals, (num_nodes, num_nodes), device=device
    ).coalesce()


def _append_chunk_topm(
    chunk_mat: torch.Tensor,
    start: int,
    M: int,
    rows_list: list,
    cols_list: list,
    vals_list: list,
):
    """对 [B, n] 块矩阵执行 pre-truncation ZeroDiag -> Top-M -> RowNorm。"""
    B, n = chunk_mat.shape
    local_idx = torch.arange(B, device=chunk_mat.device)
    global_idx = local_idx + start
    chunk_mat[local_idx, global_idx] = 0.0

    k = min(M, n)
    top_vals, top_cols = torch.topk(chunk_mat, k=k, dim=1)
    row_sums = top_vals.sum(dim=1, keepdim=True)
    norm_vals = torch.where(
        row_sums > 1e-12, top_vals / (row_sums + 1e-12), torch.zeros_like(top_vals)
    )

    nz_mask = norm_vals > 1e-12
    row_ids = global_idx.unsqueeze(1).expand(-1, k)
    rows_list.append(row_ids[nz_mask])
    cols_list.append(top_cols[nz_mask])
    vals_list.append(norm_vals[nz_mask])


# ==================== 2. 模型 1: ParityGNN (Ours) ====================
@torch.no_grad()
def precompute_parity_rwr(
    edge_index: torch.Tensor,
    num_nodes: int,
    alpha: float,
    T: int = 10,
    M: int = 32,
    chunk_size: int = 1024,
):
    """单次分块幂迭代同时计算 ZeroDiag + Top-M 奇跳与偶跳 RWR 稀疏算子。"""
    device = edge_index.device
    P_T = build_row_stochastic_T(edge_index, num_nodes)

    odd_r, odd_c, odd_v = [], [], []
    even_r, even_c, even_v = [], [], []

    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        B = end - start

        R = torch.zeros((num_nodes, B), device=device, dtype=torch.float32)
        R[start:end, torch.arange(B, device=device)] = 1.0

        R_odd = torch.zeros_like(R)
        R_even = torch.zeros_like(R)

        decay = 1.0
        for t in range(1, T + 1):
            decay *= 1.0 - alpha
            R = torch.sparse.mm(P_T, R)
            if t % 2 == 1:
                R_odd.add_(R, alpha=decay)
            else:
                R_even.add_(R, alpha=decay)

        _append_chunk_topm(R_odd.t(), start, M, odd_r, odd_c, odd_v)
        _append_chunk_topm(R_even.t(), start, M, even_r, even_c, even_v)

    pi_odd = _extract_topm_zerodiag_sparse(odd_r, odd_c, odd_v, num_nodes, device)
    pi_even = _extract_topm_zerodiag_sparse(even_r, even_c, even_v, num_nodes, device)
    return pi_odd, pi_even


def get_or_compute_parity_rwr(
    cache_dir: str,
    ds_name: str,
    noise_ratio: float,
    edge_index: torch.Tensor,
    num_nodes: int,
    alpha: float,
    T: int = 10,
    M: int = 32,
    chunk_size: int = 1024,
    noise_seed: int = 42,
):
    """带磁盘缓存的奇偶 RWR 预计算（标签无关，每个噪声档位仅计算一次）。"""
    device = edge_index.device
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        fname = (
            f"parity_{ds_name}_p{int(round(noise_ratio * 100))}"
            f"_s{noise_seed}_a{alpha:.2f}_T{T}_M{M}.pt"
        )
        cache_path = os.path.join(cache_dir, fname)
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, map_location=device, weights_only=False)
            return cached["pi_odd"].coalesce(), cached["pi_even"].coalesce()

    pi_odd, pi_even = precompute_parity_rwr(
        edge_index, num_nodes, alpha=alpha, T=T, M=M, chunk_size=chunk_size
    )
    if cache_path:
        torch.save({"pi_odd": pi_odd.cpu(), "pi_even": pi_even.cpu()}, cache_path)
    return pi_odd, pi_even


class WarmupMLP(nn.Module):
    """与主库 src/pruning_rwr.py 一致：不在输入特征 x 上做 dropout。"""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor):
        h = F.relu(self.fc1(x))
        logits = self.fc2(F.dropout(h, p=self.dropout, training=self.training))
        return logits, h


def precompute_soft_purified_rwr(
    x: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    edge_index: torch.Tensor,
    num_classes: int,
    alpha: float,
    tau: float = 0.2,
    T: int = 10,
    M: int = 32,
    chunk_size: int = 1024,
    warmup_dim: int = 64,
    warmup_epochs: int = 100,
    warmup_lr: float = 0.01,
    warmup_dropout: float = 0.5,
):
    """
    轻量 2 层 Warmup MLP -> 无 z-score 中心化 Sigmoid 软权 ->
    T 步固定点幂迭代 R <- (1-alpha) P_soft^T R + alpha E（与 compute_soft_purified_rwr_topm 一致）。
    """
    device = x.device
    num_nodes = x.size(0)

    mlp = WarmupMLP(x.size(1), warmup_dim, num_classes, dropout=warmup_dropout).to(
        device
    )
    opt = torch.optim.Adam(mlp.parameters(), lr=warmup_lr, weight_decay=5e-4)
    for _ in range(warmup_epochs):
        mlp.train()
        opt.zero_grad()
        logits, _ = mlp(x)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        opt.step()

    mlp.eval()
    with torch.no_grad():
        _, h_warm = mlp(x)
        h_norm = F.normalize(h_warm, p=2, dim=-1, eps=1e-8)
        row, col = edge_index[0], edge_index[1]
        sim = (h_norm[row] * h_norm[col]).sum(dim=-1)
        mu = sim.mean()
        w = torch.sigmoid((sim - mu) / tau)

        P_soft_T = build_row_stochastic_T(edge_index, num_nodes, edge_weight=w)

        pur_r, pur_c, pur_v = [], [], []
        for start in range(0, num_nodes, chunk_size):
            end = min(start + chunk_size, num_nodes)
            B = end - start

            E = torch.zeros((num_nodes, B), device=device, dtype=torch.float32)
            E[start:end, torch.arange(B, device=device)] = 1.0
            R = E.clone()

            for _ in range(T):
                R = (1.0 - alpha) * torch.sparse.mm(P_soft_T, R) + alpha * E

            _append_chunk_topm(R.t(), start, M, pur_r, pur_c, pur_v)

        pi_pur = _extract_topm_zerodiag_sparse(pur_r, pur_c, pur_v, num_nodes, device)
    return pi_pur


class ParityGNN(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.ln_ego = nn.LayerNorm(hidden_dim)
        self.ln_odd = nn.LayerNorm(hidden_dim)
        self.ln_even = nn.LayerNorm(hidden_dim)
        self.ln_pur = nn.LayerNorm(hidden_dim)
        self.cls = nn.Linear(4 * hidden_dim, out_dim)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        pi_odd: torch.Tensor,
        pi_even: torch.Tensor,
        pi_pur: torch.Tensor,
    ):
        h_ego = F.relu(
            self.lin_in(F.dropout(x, p=self.dropout, training=self.training))
        )
        h_odd = torch.sparse.mm(pi_odd, h_ego)
        h_even = torch.sparse.mm(pi_even, h_ego)
        h_pur = torch.sparse.mm(pi_pur, h_ego)

        z = torch.cat(
            [
                self.ln_ego(h_ego),
                self.ln_odd(h_odd),
                self.ln_even(h_even),
                self.ln_pur(h_pur),
            ],
            dim=-1,
        )
        return self.cls(F.dropout(z, p=self.dropout, training=self.training))


# ==================== 3. 模型 2: H2GCN-Lite ====================
class H2GCNLite(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.cls = nn.Linear(3 * hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_sym: torch.Tensor):
        h0 = F.relu(self.lin_in(F.dropout(x, p=self.dropout, training=self.training)))
        h1 = torch.sparse.mm(adj_sym, h0)
        h2 = torch.sparse.mm(adj_sym, h1)
        z = torch.cat([h0, h1, h2], dim=-1)
        return self.cls(F.dropout(z, p=self.dropout, training=self.training))


# ==================== 4. 模型 3: ACM-GCN ====================
class ACMGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, use_relu: bool = True):
        super().__init__()
        self.use_relu = use_relu
        self.w_low = nn.Linear(in_dim, out_dim, bias=False)
        self.w_high = nn.Linear(in_dim, out_dim, bias=False)
        self.w_id = nn.Linear(in_dim, out_dim, bias=False)

        self.att_low = nn.Linear(out_dim, 1, bias=False)
        self.att_high = nn.Linear(out_dim, 1, bias=False)
        self.att_id = nn.Linear(out_dim, 1, bias=False)
        self.att_mix = nn.Linear(3, 3, bias=False)

    def forward(self, x: torch.Tensor, adj_low: torch.Tensor):
        h_id = self.w_id(x)
        h_low = torch.sparse.mm(adj_low, self.w_low(x))
        xw_high = self.w_high(x)
        h_high = xw_high - torch.sparse.mm(adj_low, xw_high)

        if self.use_relu:
            h_id = F.relu(h_id)
            h_low = F.relu(h_low)
            h_high = F.relu(h_high)

        a_low = torch.sigmoid(self.att_low(h_low))
        a_high = torch.sigmoid(self.att_high(h_high))
        a_id = torch.sigmoid(self.att_id(h_id))
        att = F.softmax(self.att_mix(torch.cat([a_low, a_high, a_id], dim=-1)), dim=-1)

        return att[:, 0:1] * h_low + att[:, 1:2] * h_high + att[:, 2:3] * h_id


class ACMGCN(nn.Module):
    """两层 ACMGCNLayer + 线性分类头，与 run_sota_baselines.py 结构一致，logits 无非负截断。"""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.layer1 = ACMGCNLayer(in_dim, hidden_dim, use_relu=True)
        self.layer2 = ACMGCNLayer(hidden_dim, hidden_dim, use_relu=True)
        self.classifier = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_low: torch.Tensor):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.layer1(h, adj_low)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.layer2(h, adj_low)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


# ==================== 5. 模型 4: FSGNN ====================
@torch.no_grad()
def precompute_fsgnn_views(
    x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, hops: int = 3
):
    """预计算 7 个视图：ego + 3 跳无自环 + 3 跳有自环（与 Appendix B.3 一致）。"""
    adj_no_sl = build_sym_norm_adj(edge_index, num_nodes, self_loops=False)
    adj_sl = build_sym_norm_adj(edge_index, num_nodes, self_loops=True)

    views = [x]
    cur = x
    for _ in range(hops):
        cur = torch.sparse.mm(adj_no_sl, cur)
        views.append(cur)

    cur = x
    for _ in range(hops):
        cur = torch.sparse.mm(adj_sl, cur)
        views.append(cur)
    return views


class FSGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_views: int = 7,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.linears = nn.ModuleList(
            [nn.Linear(in_dim, hidden_dim) for _ in range(num_views)]
        )
        self.att = nn.Parameter(torch.ones(num_views))
        self.cls = nn.Linear(num_views * hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, views: list):
        weights = F.softmax(self.att, dim=0)
        outs = []
        for i, v in enumerate(views):
            h = F.relu(
                self.linears[i](F.dropout(v, p=self.dropout, training=self.training))
            )
            h = F.normalize(h, p=2, dim=-1, eps=1e-8)
            outs.append(weights[i] * h)
        z = torch.cat(outs, dim=-1)
        return self.cls(F.dropout(z, p=self.dropout, training=self.training))


# ==================== 6. 模型 5: GNNGuard ====================
class GNNGuardLayer(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, p0: float = 0.1, use_memory: bool = True
    ):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.p0 = p0
        self.use_memory = use_memory
        self.beta_logit = nn.Parameter(torch.tensor(0.0)) if use_memory else None

    @torch.no_grad()
    def _compute_edge_weights(self, h: torch.Tensor, edge_index: torch.Tensor):
        num_nodes = h.size(0)
        row, col = edge_index[0], edge_index[1]

        h_norm = F.normalize(h, p=2, dim=-1, eps=1e-8)
        sim = (h_norm[row] * h_norm[col]).sum(dim=-1)

        mask = sim >= self.p0
        sim_pruned = sim * mask.float()

        sim_sum = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        sim_sum.index_add_(0, row, sim_pruned)

        deg_surv = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        deg_surv.index_add_(0, row, mask.float())

        nbr_scale = deg_surv[row] / (deg_surv[row] + 1.0)
        nbr_w = torch.where(
            sim_sum[row] > 1e-8,
            (sim_pruned / (sim_sum[row] + 1e-8)) * nbr_scale,
            torch.zeros_like(sim_pruned),
        )
        self_w = 1.0 / (deg_surv + 1.0)
        return nbr_w, self_w

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, prev_weights=None):
        nbr_w, self_w = self._compute_edge_weights(h, edge_index)

        if self.use_memory and prev_weights is not None:
            beta = torch.sigmoid(self.beta_logit)
            prev_nbr_w, prev_self_w = prev_weights
            nbr_w = beta * prev_nbr_w + (1.0 - beta) * nbr_w
            self_w = beta * prev_self_w + (1.0 - beta) * self_w

        h_lin = self.lin(h)
        row, col = edge_index[0], edge_index[1]
        out = h_lin * self_w.unsqueeze(-1)
        out.index_add_(0, row, h_lin[col] * nbr_w.unsqueeze(-1))
        return out, (nbr_w.detach(), self_w.detach())


class GNNGuard(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        p0: float = 0.1,
    ):
        super().__init__()
        self.conv1 = GNNGuardLayer(in_dim, hidden_dim, p0=p0, use_memory=False)
        self.conv2 = GNNGuardLayer(hidden_dim, out_dim, p0=p0, use_memory=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        h, w1 = self.conv1(x, edge_index, prev_weights=None)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        out, _ = self.conv2(h, edge_index, prev_weights=w1)
        return out


# ==================== 7. 统一训练与评测循环 ====================
def train_loop(
    model: nn.Module,
    forward_fn,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    lr: float,
    weight_decay: float = 5e-4,
    epochs: int = 300,
) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_acc = -1.0
    best_val_loss = math.inf
    best_test_acc = 0.0

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = forward_fn()
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = forward_fn()
            val_loss = F.cross_entropy(logits[val_mask], y[val_mask]).item()
            preds = logits.argmax(dim=-1)
            val_acc = (preds[val_mask] == y[val_mask]).float().mean().item()
            test_acc = (preds[test_mask] == y[test_mask]).float().mean().item()

            if (val_acc > best_val_acc) or (
                val_acc == best_val_acc and val_loss < best_val_loss
            ):
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_test_acc = test_acc

    return best_test_acc * 100.0


def load_dataset(name: str, root: str = "./data"):
    """数据集路径与主库 get_dataset 对齐：./data/Hetero 和 ./data/Planetoid。"""
    if name == "roman-empire":
        dataset = HeterophilousGraphDataset(
            root=os.path.join(root, "Hetero"), name="Roman-empire"
        )
    elif name == "cora":
        dataset = Planetoid(root=os.path.join(root, "Planetoid"), name="Cora")
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    data = dataset[0]
    data.edge_index = to_clean_undirected(data.edge_index, data.num_nodes)
    return data, dataset.num_classes


# ==================== 8. 自动绘制 Figure 3 ====================
def plot_noise_curve(csv_path: str, out_prefix: str = "figures/fig4_noise_curve"):
    out_dir = os.path.dirname(out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    data_map = {}
    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            model = row["model"]
            p = int(round(float(row["noise_ratio"]) * 100))
            data_map.setdefault(ds, {}).setdefault(model, []).append(
                (p, float(row["mean"]), float(row["std"]))
            )

    style_cfg = {
        OUR_MODEL_NAME: {
            "label": f"{OUR_MODEL_NAME} (Ours)",
            "color": "#c0392b",
            "marker": "*",
            "ls": "-",
            "ms": 9,
            "lw": 2.3,
        },
        "H2GCN-Lite": {
            "label": "H2GCN-Lite",
            "color": "#2471a3",
            "marker": "o",
            "ls": "--",
            "ms": 6,
            "lw": 1.8,
        },
        "ACM-GCN": {
            "label": "ACM-GCN",
            "color": "#1e8449",
            "marker": "s",
            "ls": "-.",
            "ms": 6,
            "lw": 1.8,
        },
        "FSGNN": {
            "label": "FSGNN",
            "color": "#d68910",
            "marker": "^",
            "ls": ":",
            "ms": 6,
            "lw": 1.8,
        },
        "GNNGuard": {
            "label": "GNNGuard",
            "color": "#7d3c98",
            "marker": "D",
            "ls": (0, (3, 1, 1, 1)),
            "ms": 5.5,
            "lw": 1.8,
        },
    }

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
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

    handles, labels = axes[0].get_legend_handles_labels()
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


# ==================== 9. 主入口 ====================
def main():
    default_models = [OUR_MODEL_NAME, "H2GCN-Lite", "ACM-GCN", "FSGNN", "GNNGuard"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["roman-empire", "cora"],
        choices=["roman-empire", "cora"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=default_models,
        choices=default_models,
    )
    parser.add_argument("--cache_dir", type=str, default="./cache_rwr")
    parser.add_argument(
        "--out_csv", type=str, default="results/noise_curve_5models.csv"
    )
    parser.add_argument("--fig_prefix", type=str, default="figures/fig4_noise_curve")
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")
    )

    configs = {
        "roman-empire": {"hidden_dim": 128, "dropout": 0.3, "lr": 0.005, "alpha": 0.50},
        "cora": {"hidden_dim": 64, "dropout": 0.6, "lr": 0.01, "alpha": 0.15},
    }
    noise_ratios = [0.0, 0.1, 0.2, 0.3, 0.4]
    selected_models = args.models

    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    all_rows = []

    for ds_name in args.datasets:
        cfg = configs[ds_name]
        data, num_classes = load_dataset(ds_name, root=args.data_root)
        splits = generate_splits(data, num_splits=args.splits, seed=42)

        x = data.x.to(device)
        y = data.y.to(device)
        clean_ei = data.edge_index.to(device)
        n = data.num_nodes

        print(f"\n==================== {ds_name.upper()} ====================")
        for p in noise_ratios:
            t0 = time.time()
            scores = {m: [] for m in selected_models}

            # 每档噪声固定 seed=42 生成一张扰动图，所有模型与 10 折共享
            noisy_ei = inject_random_noise_edges(clean_ei, n, noise_ratio=p, seed=42)

            # 标签无关算子仅需在 split 循环外预计算一次
            pi_odd = pi_even = None
            if OUR_MODEL_NAME in selected_models:
                pi_odd, pi_even = get_or_compute_parity_rwr(
                    cache_dir=args.cache_dir,
                    ds_name=ds_name,
                    noise_ratio=p,
                    edge_index=noisy_ei,
                    num_nodes=n,
                    alpha=cfg["alpha"],
                    T=10,
                    M=32,
                    noise_seed=42,
                )

            adj_sym = (
                build_sym_norm_adj(noisy_ei, n, self_loops=False)
                if "H2GCN-Lite" in selected_models
                else None
            )
            adj_sl = (
                build_sym_norm_adj(noisy_ei, n, self_loops=True)
                if "ACM-GCN" in selected_models
                else None
            )
            views = (
                precompute_fsgnn_views(x, noisy_ei, n, hops=3)
                if "FSGNN" in selected_models
                else None
            )

            for s in range(args.splits):
                seed = 42 + s
                tr_mask, va_mask, te_mask = splits[s]
                tr_mask = tr_mask.to(device)
                va_mask = va_mask.to(device)
                te_mask = te_mask.to(device)

                # --- 1. ParityGNN (Ours) ---
                if OUR_MODEL_NAME in selected_models:
                    set_seed(seed)
                    pi_pur = precompute_soft_purified_rwr(
                        x,
                        y,
                        tr_mask,
                        noisy_ei,
                        num_classes,
                        alpha=cfg["alpha"],
                        tau=0.2,
                        T=10,
                        M=32,
                    )
                    m_ours = ParityGNN(
                        x.size(1),
                        cfg["hidden_dim"],
                        num_classes,
                        dropout=cfg["dropout"],
                    ).to(device)
                    scores[OUR_MODEL_NAME].append(
                        train_loop(
                            m_ours,
                            lambda: m_ours(x, pi_odd, pi_even, pi_pur),
                            y,
                            tr_mask,
                            va_mask,
                            te_mask,
                            lr=cfg["lr"],
                            epochs=args.epochs,
                        )
                    )

                # --- 2. H2GCN-Lite ---
                if "H2GCN-Lite" in selected_models:
                    set_seed(seed)
                    m_h2 = H2GCNLite(
                        x.size(1),
                        cfg["hidden_dim"],
                        num_classes,
                        dropout=cfg["dropout"],
                    ).to(device)
                    scores["H2GCN-Lite"].append(
                        train_loop(
                            m_h2,
                            lambda: m_h2(x, adj_sym),
                            y,
                            tr_mask,
                            va_mask,
                            te_mask,
                            lr=cfg["lr"],
                            epochs=args.epochs,
                        )
                    )

                # --- 3. ACM-GCN ---
                if "ACM-GCN" in selected_models:
                    set_seed(seed)
                    m_acm = ACMGCN(
                        x.size(1),
                        cfg["hidden_dim"],
                        num_classes,
                        dropout=cfg["dropout"],
                    ).to(device)
                    scores["ACM-GCN"].append(
                        train_loop(
                            m_acm,
                            lambda: m_acm(x, adj_sl),
                            y,
                            tr_mask,
                            va_mask,
                            te_mask,
                            lr=cfg["lr"],
                            epochs=args.epochs,
                        )
                    )

                # --- 4. FSGNN ---
                if "FSGNN" in selected_models:
                    set_seed(seed)
                    m_fs = FSGNN(
                        x.size(1),
                        cfg["hidden_dim"],
                        num_classes,
                        num_views=7,
                        dropout=cfg["dropout"],
                    ).to(device)
                    scores["FSGNN"].append(
                        train_loop(
                            m_fs,
                            lambda: m_fs(views),
                            y,
                            tr_mask,
                            va_mask,
                            te_mask,
                            lr=cfg["lr"],
                            epochs=args.epochs,
                        )
                    )

                # --- 5. GNNGuard ---
                if "GNNGuard" in selected_models:
                    set_seed(seed)
                    m_guard = GNNGuard(
                        x.size(1),
                        cfg["hidden_dim"],
                        num_classes,
                        dropout=cfg["dropout"],
                        p0=0.1,
                    ).to(device)
                    scores["GNNGuard"].append(
                        train_loop(
                            m_guard,
                            lambda: m_guard(x, noisy_ei),
                            y,
                            tr_mask,
                            va_mask,
                            te_mask,
                            lr=cfg["lr"],
                            epochs=args.epochs,
                        )
                    )

            elapsed = time.time() - t0
            print(f"\n[Noise {int(p * 100):2d}%] ({elapsed:.1f}s)")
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

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "model", "noise_ratio", "mean", "std"]
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved CSV to {args.out_csv}")

    plot_noise_curve(args.out_csv, out_prefix=args.fig_prefix)


if __name__ == "__main__":
    main()
