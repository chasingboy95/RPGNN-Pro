from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import degree, remove_self_loops
from tqdm import tqdm

from src.pruning_rwr import (
    _cache_key,
    _load_cache,
    _save_cache,
    compute_edge_cosine,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()

_V2_CACHE_VERSION = 2


def _extract_topm_sparse_zero_diag(
    R: torch.Tensor,
    start: int,
    end: int,
    m: int,
    eps: float = 1e-12,
):
    """在 Top-M 截断前清零对角线，再对非零邻居做列(目标节点)归一化。"""
    bs = end - start
    device = R.device
    idx_n = torch.arange(start, end, device=device)
    idx_b = torch.arange(bs, device=device)
    R[idx_n, idx_b] = 0.0

    top_v, top_i = torch.topk(R, k=m, dim=0)  # [m, bs]
    col_sum = top_v.sum(dim=0, keepdim=True)
    top_v = torch.where(
        col_sum > eps, top_v / col_sum.clamp(min=eps), torch.zeros_like(top_v)
    )

    target_nodes = torch.arange(start, end, device=device).unsqueeze(0).expand(m, bs)
    rows = target_nodes.reshape(-1)
    cols = top_i.reshape(-1)
    vals = top_v.reshape(-1)

    nz = vals > eps
    return rows[nz], cols[nz], vals[nz]


@torch.no_grad()
def compute_parity_rwr_topm(
    edge_index: torch.Tensor,
    num_nodes: int,
    alpha: float = 0.5,
    num_iters: int = 10,
    top_m: int = 32,
    chunk_size: int = 1024,
    device: str = "cpu",
    show_progress: bool = False,
):
    """
    无自环奇偶解耦零对角线 RWR：
    单次幂迭代同步输出 (Pi_odd, Pi_even, Pi_all)，避免奇偶跳信号相消。
    """
    ei, _ = remove_self_loops(edge_index.to(device))
    if ei.size(1) == 0:
        empty = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            (num_nodes, num_nodes),
            device=device,
        ).coalesce()
        return empty, empty, empty

    col = ei[1]
    deg = degree(col, num_nodes=num_nodes).clamp(min=1.0)
    val = 1.0 / deg[col]
    P = torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=device
    ).coalesce()

    m = min(top_m, num_nodes)
    odd_r, odd_c, odd_v = [], [], []
    even_r, even_c, even_v = [], [], []
    all_r, all_c, all_v = [], [], []

    chunk_starts = range(0, num_nodes, chunk_size)
    if show_progress and num_nodes > chunk_size:
        chunk_starts = tqdm(chunk_starts, desc="Parity RWR", leave=False)

    for start in chunk_starts:
        end = min(start + chunk_size, num_nodes)
        bs = end - start

        R = torch.zeros((num_nodes, bs), device=device)
        R[torch.arange(start, end, device=device), torch.arange(bs, device=device)] = (
            1.0
        )
        R_odd = torch.zeros_like(R)
        R_even = torch.zeros_like(R)

        weight = 1.0
        for t in range(1, num_iters + 1):
            R = torch.sparse.mm(P, R)
            weight *= 1.0 - alpha
            if t % 2 == 1:
                R_odd.add_(R, alpha=weight)
            else:
                R_even.add_(R, alpha=weight)

        R_all = R_odd + R_even

        r, c, v = _extract_topm_sparse_zero_diag(R_odd, start, end, m)
        odd_r.append(r)
        odd_c.append(c)
        odd_v.append(v)

        r, c, v = _extract_topm_sparse_zero_diag(R_even, start, end, m)
        even_r.append(r)
        even_c.append(c)
        even_v.append(v)

        r, c, v = _extract_topm_sparse_zero_diag(R_all, start, end, m)
        all_r.append(r)
        all_c.append(c)
        all_v.append(v)

    def _pack(rs, cs, vs):
        idx = torch.stack([torch.cat(rs), torch.cat(cs)], dim=0)
        return torch.sparse_coo_tensor(
            idx, torch.cat(vs), (num_nodes, num_nodes), device=device
        ).coalesce()

    return (
        _pack(odd_r, odd_c, odd_v),
        _pack(even_r, even_c, even_v),
        _pack(all_r, all_c, all_v),
    )


@torch.no_grad()
def compute_soft_purified_rwr_topm(
    edge_index: torch.Tensor,
    h_sim: torch.Tensor,
    num_nodes: int,
    alpha: float = 0.5,
    temp: float = 0.2,
    num_iters: int = 10,
    top_m: int = 32,
    chunk_size: int = 1024,
    soft_mode: str = "soft",  # "soft" | "random"
    device: str = "cpu",
    show_progress: bool = False,
):
    """
    解析连续软净化 RWR：
    基于 Warmup 相似度构造无放大中心化边权 w_uv = sigmoid((s_uv - mu) / temp)，
    仅需 1 次确定性 RWR；当特征无区分度时自动平滑退化为均匀转移矩阵。
    """
    ei, _ = remove_self_loops(edge_index.to(device))
    if ei.size(1) == 0:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            (num_nodes, num_nodes),
            device=device,
        ).coalesce()

    if soft_mode == "soft":
        sim = compute_edge_cosine(ei, h_sim.to(device))
        mu = sim.mean()
        w = torch.sigmoid((sim - mu) / max(temp, 1e-6))
    elif soft_mode == "random":
        w = torch.rand(ei.size(1), device=device)
    else:
        raise ValueError(f"Unsupported soft_mode: {soft_mode}")

    col = ei[1]
    deg_w = torch.zeros(num_nodes, dtype=w.dtype, device=device)
    deg_w.index_add_(0, col, w)
    val = w / deg_w[col].clamp(min=1e-12)
    P_soft = torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=device
    ).coalesce()

    m = min(top_m, num_nodes)
    pur_r, pur_c, pur_v = [], [], []

    chunk_starts = range(0, num_nodes, chunk_size)
    if show_progress and num_nodes > chunk_size:
        chunk_starts = tqdm(chunk_starts, desc="Soft-Purified RWR", leave=False)

    for start in chunk_starts:
        end = min(start + chunk_size, num_nodes)
        bs = end - start

        E_chunk = torch.zeros((num_nodes, bs), device=device)
        E_chunk[
            torch.arange(start, end, device=device), torch.arange(bs, device=device)
        ] = 1.0
        R = E_chunk.clone()

        for _ in range(num_iters):
            R = (1.0 - alpha) * torch.sparse.mm(P_soft, R) + alpha * E_chunk

        r, c, v = _extract_topm_sparse_zero_diag(R, start, end, m)
        pur_r.append(r)
        pur_c.append(c)
        pur_v.append(v)

    idx = torch.stack([torch.cat(pur_r), torch.cat(pur_c)], dim=0)
    return torch.sparse_coo_tensor(
        idx, torch.cat(pur_v), (num_nodes, num_nodes), device=device
    ).coalesce()


def get_or_build_v2_operators(
    dataset_name: str,
    split_id: int,
    edge_index: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    tr_mask: torch.Tensor,
    num_nodes: int,
    alpha: float = 0.5,
    temp: float = 0.2,
    top_m: int = 32,
    soft_mode: str = "soft",
    cache_dir: str = "./cache_v2",
    use_cache: bool = True,
    device: str = "cpu",
    show_progress: bool = False,
):
    """返回字典 {'odd': Pi_odd, 'even': Pi_even, 'all': Pi_all, 'pur': Pi_pur}。"""
    device = torch.device(device)
    cache_root = Path(cache_dir)

    parity_ops = None
    if use_cache:
        backend = (
            (device.type, torch.version.cuda, torch.cuda.get_device_name(device))
            if device.type == "cuda"
            else device.type
        )
        parity_key = _cache_key(
            (
                _V2_CACHE_VERSION,
                "parity",
                torch.__version__,
                backend,
                num_nodes,
                alpha,
                top_m,
            ),
            edge_index,
        )
        parity_path = (
            cache_root / f"{dataset_name}_parity_a{alpha}_m{top_m}_{parity_key}.pt"
        )
        parity_ops = _load_cache(parity_path)

    if parity_ops is None:
        pi_odd, pi_even, pi_all = compute_parity_rwr_topm(
            edge_index,
            num_nodes,
            alpha=alpha,
            top_m=top_m,
            device=device,
            show_progress=show_progress and num_nodes > 4096,
        )
        parity_ops = {"odd": pi_odd.cpu(), "even": pi_even.cpu(), "all": pi_all.cpu()}
        if use_cache:
            _save_cache(parity_path, parity_ops)

    pi_odd = parity_ops["odd"].to(device)
    pi_even = parity_ops["even"].to(device)
    pi_all = parity_ops["all"].to(device)

    pi_pur = None
    if use_cache:
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        rng_states = [torch.get_rng_state()] + (
            [cuda_rng] if cuda_rng is not None else []
        )
        pur_key = _cache_key(
            (
                _V2_CACHE_VERSION,
                "soft_pur",
                parity_key,
                split_id,
                temp,
                soft_mode,
                int(y.max().item()),
            ),
            x,
            tr_mask,
            y[tr_mask],
            *rng_states,
        )
        pur_path = (
            cache_root / f"{dataset_name}_sp{split_id}_t{temp}_{soft_mode}_{pur_key}.pt"
        )
        cached = _load_cache(pur_path)
        if cached is not None:
            torch.set_rng_state(cached["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(cached["cuda_rng"], device)
            pi_pur = cached["pur"].to(device)

    if pi_pur is None:
        h_sim = get_warmup_features(
            x, y, tr_mask, device=device, show_progress=show_progress
        )
        pi_pur = compute_soft_purified_rwr_topm(
            edge_index,
            h_sim,
            num_nodes,
            alpha=alpha,
            temp=temp,
            top_m=top_m,
            soft_mode=soft_mode,
            device=device,
            show_progress=show_progress and num_nodes > 4096,
        )
        if use_cache:
            _save_cache(
                pur_path,
                {
                    "pur": pi_pur.cpu(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None
                    ),
                },
            )

    return {"odd": pi_odd, "even": pi_even, "all": pi_all, "pur": pi_pur}


class RPGNNv2(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_ops: int,
        dropout: float = 0.5,
        use_gate: bool = True,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_gate = use_gate
        self.use_layernorm = use_layernorm
        self.num_channels = 1 + num_ops

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        if use_layernorm:
            self.norms = nn.ModuleList(
                [nn.LayerNorm(hidden_dim) for _ in range(self.num_channels)]
            )
        if use_gate:
            self.gate = nn.Linear(hidden_dim * self.num_channels, self.num_channels)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

        self.classifier = nn.Linear(hidden_dim * self.num_channels, out_dim)

    def forward(self, x: torch.Tensor, operators: list):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h_ego = F.relu(self.input_proj(x))
        channels = [h_ego] + [torch.sparse.mm(op, h_ego) for op in operators]

        if self.use_layernorm:
            channels = [norm(c) for norm, c in zip(self.norms, channels)]

        z_cat = torch.cat(channels, dim=-1)
        if self.use_gate:
            g = float(self.num_channels) * F.softmax(self.gate(z_cat), dim=-1)
            z = torch.cat([g[:, i : i + 1] * c for i, c in enumerate(channels)], dim=-1)
        else:
            z = z_cat

        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.classifier(z)
