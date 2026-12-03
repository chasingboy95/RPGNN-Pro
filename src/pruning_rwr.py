import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

torch.sparse.check_sparse_tensor_invariants.disable()

from torch_geometric.utils import add_self_loops, degree, to_undirected


class WarmupMLP(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h_drop = F.dropout(h, p=self.dropout, training=self.training)
        return self.fc2(h_drop), h


def get_warmup_features(
    x,
    y,
    train_mask,
    val_mask=None,
    hidden_dim=64,
    epochs=100,
    lr=0.01,
    wd=5e-4,
    device="cpu",
    show_progress: bool = False,
):
    """使用训练节点优化 MLP，返回最后一轮的节点表示。

    val_mask 保留用于兼容旧调用。
    """
    num_classes = int(y.max().item()) + 1
    model = WarmupMLP(x.size(1), hidden_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    x_dev, y_dev = x.to(device), y.to(device)
    tr_mask = train_mask.to(device)

    epoch_iter = (
        tqdm(range(epochs), desc="MLP Warmup", leave=False)
        if show_progress
        else range(epochs)
    )
    model.train()
    for _ in epoch_iter:
        optimizer.zero_grad()
        logits, _ = model(x_dev)
        loss = F.cross_entropy(logits[tr_mask], y_dev[tr_mask])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        _, h = model(x_dev)
    return h.detach()


def compute_edge_cosine(edge_index: torch.Tensor, h: torch.Tensor, eps: float = 1e-8):
    src, dst = edge_index[0], edge_index[1]
    h_norm = F.normalize(h, p=2, dim=-1, eps=eps)
    return (h_norm[src] * h_norm[dst]).sum(dim=-1)


def prune_edges_one_step(
    edge_index: torch.Tensor,
    h: torch.Tensor,
    num_nodes: int,
    mode: str = "prob",  # "prob" | "deterministic" | "random"
    rule: str = "or",  # "or" (宽松保护同类边) | "and" (激进删异配边)
    target_keep_ratio: float = None,
):
    """单轮剪枝：修复区间倒挂问题，支持等预算对照（deterministic / random）。"""
    if edge_index.size(1) == 0:
        return edge_index

    # 仅对无向边的单向代表 (u < v) 做判定，保证剪枝严格对称
    mask_upper = edge_index[0] < edge_index[1]
    u_edge = edge_index[:, mask_upper]
    if u_edge.size(1) == 0:
        return edge_index

    sim = compute_edge_cosine(u_edge, h)
    num_u = u_edge.size(1)

    if mode == "prob":
        s_mean = sim.mean()
        # 计算每个节点邻接边的最小相似度（替换原来的 s_max）
        s_min = torch.full((num_nodes,), 1.0, device=h.device)
        s_min.scatter_reduce_(0, u_edge[0], sim, reduce="amin", include_self=True)
        s_min.scatter_reduce_(0, u_edge[1], sim, reduce="amin", include_self=True)

        # 在低相似度不确定区 [min(s_min, s_mean), max(s_min, s_mean)] 内采样软阈值
        low = torch.minimum(s_min, s_mean)
        high = torch.maximum(s_min, s_mean)
        tau = low + torch.rand(num_nodes, device=h.device) * (high - low)

        cond_u = sim >= tau[u_edge[0]]
        cond_v = sim >= tau[u_edge[1]]
        keep_mask = (cond_u | cond_v) if rule == "or" else (cond_u & cond_v)

    elif mode == "deterministic":
        assert target_keep_ratio is not None
        k_keep = max(1, int(num_u * target_keep_ratio))
        _, top_idx = torch.topk(sim, k_keep)
        keep_mask = torch.zeros(num_u, dtype=torch.bool, device=h.device)
        keep_mask[top_idx] = True

    elif mode == "random":
        assert target_keep_ratio is not None
        k_keep = max(1, int(num_u * target_keep_ratio))
        perm = torch.randperm(num_u, device=h.device)[:k_keep]
        keep_mask = torch.zeros(num_u, dtype=torch.bool, device=h.device)
        keep_mask[perm] = True
    else:
        raise ValueError(f"Unknown pruning mode: {mode}")

    kept = u_edge[:, keep_mask]
    return to_undirected(kept, num_nodes=num_nodes)


@torch.no_grad()
def compute_sparse_rwr_topm(
    edge_index: torch.Tensor,
    num_nodes: int,
    alpha: float = 0.5,
    num_iters: int = 10,
    top_m: int = 32,
    chunk_size: int = 1024,
    device: str = "cpu",
    show_progress: bool = False,
    desc: str = "RWR Chunks",
):
    """
    分块稀疏幂迭代计算 RWR，并仅保留每个节点的 Top-M 邻居：
    R^(t+1) = (1 - alpha) * P * R^(t) + alpha * I
    复杂度从 O(N^2) 降至稀疏级，可轻松扩展至 2 万+ 节点大图。
    """
    # 显式添加自环，防止孤立节点导致除零
    ei, _ = add_self_loops(edge_index.to(device), num_nodes=num_nodes)
    row, col = ei[0], ei[1]
    deg = degree(col, num_nodes=num_nodes).clamp(min=1.0)
    val = 1.0 / deg[col]  # 列归一化转移矩阵 P = A D^{-1}
    P = torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=device
    ).coalesce()

    all_rows, all_cols, all_vals = [], [], []
    m = min(top_m, num_nodes)

    chunk_starts = range(0, num_nodes, chunk_size)
    if show_progress and num_nodes > chunk_size:
        chunk_starts = tqdm(chunk_starts, desc=desc, leave=False)

    for start in chunk_starts:
        end = min(start + chunk_size, num_nodes)
        bs = end - start

        E_chunk = torch.zeros((num_nodes, bs), device=device)
        E_chunk[
            torch.arange(start, end, device=device), torch.arange(bs, device=device)
        ] = 1.0
        R = E_chunk.clone()

        for _ in range(num_iters):
            R = (1.0 - alpha) * torch.sparse.mm(P, R) + alpha * E_chunk

        # R[:, j] 是节点 (start + j) 的 RWR 访问分布，取 Top-M 并归一化
        top_v, top_i = torch.topk(R, k=m, dim=0)  # [m, bs]
        top_v = top_v / (top_v.sum(dim=0, keepdim=True) + 1e-12)

        target_nodes = (
            torch.arange(start, end, device=device).unsqueeze(0).expand(m, bs)
        )
        all_rows.append(target_nodes.reshape(-1))
        all_cols.append(top_i.reshape(-1))
        all_vals.append(top_v.reshape(-1))

    idx = torch.stack([torch.cat(all_rows), torch.cat(all_cols)], dim=0)
    vals = torch.cat(all_vals)
    return torch.sparse_coo_tensor(
        idx, vals, (num_nodes, num_nodes), device=device
    ).coalesce()


def build_multiscale_rwr_operators(
    edge_index: torch.Tensor,
    h_sim: torch.Tensor,
    num_nodes: int,
    K: int = 4,
    S: int = 5,
    alpha: float = 0.5,
    top_m: int = 32,
    prune_mode: str = "prob",
    prune_rule: str = "or",
    device: str = "cpu",
    show_progress: bool = False,
):
    """
    构建 K+1 个尺度的期望 RWR 传播算子列表 [S_0, S_1, ..., S_K]：
    - S_0: 原始图 RWR（保留跨类桥接路径）
    - S_k (k>=1): S 次蒙特卡洛概率剪枝后的平均 RWR 算子
    """
    original = compute_sparse_rwr_topm(
        edge_index,
        num_nodes,
        alpha=alpha,
        top_m=top_m,
        device=device,
        show_progress=show_progress and num_nodes > 4096,
        desc="RWR (k=0)",
    )
    pruned = _build_pruned_rwr_operators(
        edge_index, h_sim, num_nodes, K, S, alpha, top_m, prune_mode,
        prune_rule, device, show_progress,
    )
    return [original, *pruned]


def _build_pruned_rwr_operators(
    edge_index, h_sim, num_nodes, K, S, alpha, top_m, prune_mode,
    prune_rule, device, show_progress,
):
    if K == 0:
        return []

    num_trials = S if prune_mode == "prob" else 1
    pbar = (
        tqdm(total=num_trials * K, desc="Build Pruned RWR Operators", leave=False)
        if show_progress
        else None
    )
    chunk_pbar = show_progress and num_nodes > 4096

    # 蒙特卡洛采样 S 次轨迹
    mc_accum = [None for _ in range(K)]

    for trial_idx in range(num_trials):
        curr_ei = edge_index.to(device)
        for k in range(K):
            if pbar is not None:
                pbar.set_postfix_str(
                    f"MC {trial_idx + 1}/{num_trials}, k={k + 1}/{K}", refresh=False
                )
            curr_ei = prune_edges_one_step(
                curr_ei,
                h_sim,
                num_nodes,
                mode=prune_mode,
                rule=prune_rule,
                target_keep_ratio=0.85 if prune_mode != "prob" else None,
            )
            Sk = compute_sparse_rwr_topm(
                curr_ei,
                num_nodes,
                alpha=alpha,
                top_m=top_m,
                device=device,
                show_progress=chunk_pbar,
                desc=f"RWR (MC {trial_idx + 1}/{num_trials}, k={k + 1})",
            )
            mc_accum[k] = Sk if mc_accum[k] is None else (mc_accum[k] + Sk).coalesce()
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    operators = []
    for k in range(K):
        avg_Sk = torch.sparse_coo_tensor(
            mc_accum[k].indices(),
            mc_accum[k].values() / float(num_trials),
            (num_nodes, num_nodes),
            device=device,
        ).coalesce()
        operators.append(avg_Sk)

    return operators


# Bump the version when warmup, pruning, or RWR implementation changes.
_CACHE_VERSION = 1


def _cache_key(settings, *tensors):
    digest = hashlib.sha256(repr((_CACHE_VERSION, settings)).encode())
    for tensor in tensors:
        tensor = tensor.detach().cpu().contiguous()
        digest.update(repr((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _load_cache(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (FileNotFoundError, EOFError, RuntimeError, pickle.UnpicklingError):
        return None


def _save_cache(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temp_path = Path(f.name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def get_or_build_operators(
    dataset_name: str,
    split_id: int,
    edge_index: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    tr_mask: torch.Tensor,
    num_nodes: int,
    K: int = 4,
    S: int = 5,
    alpha: float = 0.5,
    top_m: int = 32,
    prune_mode: str = "prob",
    prune_rule: str = "or",
    cache_dir: str = "./cache",
    use_cache: bool = True,
    device: str = "cpu",
    show_progress: bool = False,
):
    """Share the original RWR and cache each split's supervised pruning separately."""
    if K > 0 and prune_mode == "prob" and S < 1:
        raise ValueError("Probabilistic pruning requires at least one sample")

    device = torch.device(device)
    original = None
    if use_cache:
        cache_root = Path(cache_dir)
        backend = device.type
        if device.type == "cuda":
            backend = (backend, torch.version.cuda, torch.cuda.get_device_name(device))
        original_key = _cache_key(
            (torch.__version__, torch.get_default_dtype(), backend, num_nodes, alpha, top_m),
            edge_index,
        )
        original_path = cache_root / (
            f"{dataset_name}_S0_a{alpha}_m{top_m}_{original_key}.pt"
        )
        original = _load_cache(original_path)

    if original is None:
        original = compute_sparse_rwr_topm(
            edge_index,
            num_nodes,
            alpha=alpha,
            top_m=top_m,
            device=device,
            show_progress=show_progress and num_nodes > 4096,
            desc="RWR (k=0)",
        )
        if use_cache:
            _save_cache(original_path, original.cpu())
    original = original.to(device)

    if K == 0:
        return [original]

    if use_cache:
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        rng_states = [torch.get_rng_state()]
        if cuda_rng is not None:
            rng_states.append(cuda_rng)
        # Warmup reads training labels and uses the full class count for its output size.
        pruned_key = _cache_key(
            (original_key, split_id, K, S, prune_mode, prune_rule, int(y.max().item())),
            x, tr_mask, y[tr_mask], *rng_states,
        )
        pruned_path = cache_root / (
            f"{dataset_name}_sp{split_id}_K{K}_S{S}_a{alpha}_m{top_m}_"
            f"{prune_mode}_{prune_rule}_{pruned_key}.pt"
        )
        cached = _load_cache(pruned_path)
        if cached is not None:
            # Match the model initialization and dropout stream after uncached preprocessing.
            torch.set_rng_state(cached["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(cached["cuda_rng"], device)
            return [original, *(op.to(device) for op in cached["operators"])]

    h_sim = get_warmup_features(
        x, y, tr_mask, device=device, show_progress=show_progress
    )
    pruned = _build_pruned_rwr_operators(
        edge_index, h_sim, num_nodes, K, S, alpha, top_m, prune_mode,
        prune_rule, device, show_progress,
    )
    if use_cache:
        _save_cache(
            pruned_path,
            {
                "operators": [op.cpu() for op in pruned],
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                ),
            },
        )
    return [original, *pruned]


def strip_diagonal_and_rownorm(
    sp_mat: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    """去除稀疏 RWR 矩阵的对角线自权，并对非对角邻居权重重新做行归一化。"""
    sp_mat = sp_mat.coalesce()
    idx = sp_mat.indices()
    val = sp_mat.values()
    num_nodes = sp_mat.size(0)

    mask = idx[0] != idx[1]
    off_idx = idx[:, mask]
    off_val = val[mask]

    if off_val.numel() == 0:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=sp_mat.device),
            torch.empty((0,), dtype=val.dtype, device=sp_mat.device),
            (num_nodes, num_nodes),
            device=sp_mat.device,
        ).coalesce()

    row_sum = torch.zeros(num_nodes, dtype=off_val.dtype, device=sp_mat.device)
    row_sum.index_add_(0, off_idx[0], off_val)
    norm_val = off_val / row_sum[off_idx[0]].clamp(min=eps)

    return torch.sparse_coo_tensor(
        off_idx, norm_val, (num_nodes, num_nodes), device=sp_mat.device
    ).coalesce()
