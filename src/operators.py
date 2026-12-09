"""Parity-decoupled RWR and continuous soft-purified RWR sparse operators."""

from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import degree, remove_self_loops
from tqdm import tqdm

from src.graph_ops import (
    cache_key,
    load_cache,
    pack_sparse_coo,
    save_cache,
    unpack_sparse_coo,
)

torch.sparse.check_sparse_tensor_invariants.disable()

_V2_CACHE_VERSION = 2

# Bounded process-local caches (zero impact on numerics; avoids redundant disk I/O & H2D copies)
_PARITY_MEM_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_WARMUP_MEM_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_PARITY_MEM_LIMIT = 8
_WARMUP_MEM_LIMIT = 64


def clear_operator_memory_cache() -> None:
    """Clear in-memory parity and warmup caches (useful for cold/disk cache benchmarks)."""
    _PARITY_MEM_CACHE.clear()
    _WARMUP_MEM_CACHE.clear()


def _put_lru(cache: OrderedDict, key, value, maxsize: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maxsize:
        cache.popitem(last=False)


class WarmupMLP(nn.Module):
    """Lightweight 2-layer feature MLP for warmup node embeddings (no input dropout)."""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor):
        h = F.relu(self.fc1(x))
        h_drop = F.dropout(h, p=self.dropout, training=self.training)
        return self.fc2(h_drop), h


def get_warmup_features(
    x: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    hidden_dim: int = 64,
    epochs: int = 100,
    lr: float = 0.01,
    wd: float = 5e-4,
    device="cpu",
    show_progress: bool = False,
) -> torch.Tensor:
    """Train WarmupMLP on training nodes and return detached hidden representations."""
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
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x_dev)
        loss = F.cross_entropy(logits[tr_mask], y_dev[tr_mask])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        _, h = model(x_dev)
    return h.detach().clone()


def compute_edge_cosine(
    edge_index: torch.Tensor, h: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Compute per-edge cosine similarity between endpoint representations."""
    src, dst = edge_index[0], edge_index[1]
    h_norm = F.normalize(h, p=2, dim=-1, eps=eps)
    return (h_norm[src] * h_norm[dst]).sum(dim=-1)


def _extract_topm_sparse(
    R: torch.Tensor,
    start: int,
    end: int,
    m: int,
    zero_diag: bool = True,
    eps: float = 1e-12,
):
    """Pre-truncation ZeroDiag -> Top-M -> RowNorm extraction for a node chunk."""
    bs = end - start
    device = R.device
    if zero_diag:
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
    zero_diag: bool = True,
    chunk_size: int = 1024,
    need_all: bool = True,
    device="cpu",
    show_progress: bool = False,
):
    """Self-loop-free parity-decoupled RWR returning (Pi_odd, Pi_even, Pi_all_or_None)."""
    ei, _ = remove_self_loops(edge_index.to(device))
    if ei.size(1) == 0:
        empty = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            (num_nodes, num_nodes),
            device=device,
        ).coalesce()
        return empty, empty, (empty if need_all else None)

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

        if need_all:
            R_all = R_odd + R_even

        r, c, v = _extract_topm_sparse(R_odd, start, end, m, zero_diag=zero_diag)
        odd_r.append(r)
        odd_c.append(c)
        odd_v.append(v)

        r, c, v = _extract_topm_sparse(R_even, start, end, m, zero_diag=zero_diag)
        even_r.append(r)
        even_c.append(c)
        even_v.append(v)

        if need_all:
            r, c, v = _extract_topm_sparse(R_all, start, end, m, zero_diag=zero_diag)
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
        _pack(all_r, all_c, all_v) if need_all else None,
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
    zero_diag: bool = True,
    chunk_size: int = 1024,
    soft_mode: str = "soft",  # "soft" | "random"
    device="cpu",
    show_progress: bool = False,
) -> torch.Tensor:
    """Continuous soft-purified RWR with centered sigmoid weights w_uv = sigmoid((s_uv - mu) / temp)."""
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

        r, c, v = _extract_topm_sparse(R, start, end, m, zero_diag=zero_diag)
        pur_r.append(r)
        pur_c.append(c)
        pur_v.append(v)

    idx = torch.stack([torch.cat(pur_r), torch.cat(pur_c)], dim=0)
    return torch.sparse_coo_tensor(
        idx, torch.cat(pur_v), (num_nodes, num_nodes), device=device
    ).coalesce()


def _get_or_train_warmup_features(
    x: torch.Tensor,
    y: torch.Tensor,
    tr_mask: torch.Tensor,
    split_id: int,
    backend,
    cache_root: Path,
    use_cache: bool,
    device: torch.device,
    show_progress: bool = False,
) -> torch.Tensor:
    """Get WarmupMLP representations with exact RNG state preservation across noise/hyperparams."""
    if not use_cache:
        return get_warmup_features(
            x, y, tr_mask, device=device, show_progress=show_progress
        )

    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    rng_states = [torch.get_rng_state()] + ([cuda_rng] if cuda_rng is not None else [])
    w_key = cache_key(
        (
            _V2_CACHE_VERSION,
            "warmup",
            torch.__version__,
            backend,
            split_id,
            int(y.max().item()),
        ),
        x,
        tr_mask,
        y[tr_mask],
        *rng_states,
    )

    cached = _WARMUP_MEM_CACHE.get(w_key)
    if cached is not None:
        _WARMUP_MEM_CACHE.move_to_end(w_key)
    else:
        w_path = cache_root / f"warmup_sp{split_id}_{w_key}.pt"
        cached = load_cache(w_path)
        if cached is not None:
            _put_lru(_WARMUP_MEM_CACHE, w_key, cached, _WARMUP_MEM_LIMIT)

    if cached is not None:
        torch.set_rng_state(cached["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(cached["cuda_rng"], device)
        return cached["h_sim"].to(device)

    h_sim = get_warmup_features(
        x, y, tr_mask, device=device, show_progress=show_progress
    )
    payload = {
        "h_sim": h_sim.detach().cpu(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        ),
    }
    _put_lru(_WARMUP_MEM_CACHE, w_key, payload, _WARMUP_MEM_LIMIT)
    save_cache(cache_root / f"warmup_sp{split_id}_{w_key}.pt", payload)
    return h_sim


def get_or_build_operators(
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
    zero_diag: bool = True,
    soft_mode: str = "soft",
    need_all: bool = False,
    cache_dir: str = "./cache",
    use_cache: bool = True,
    device="cpu",
    show_progress: bool = False,
) -> dict:
    """Return {'odd': Pi_odd, 'even': Pi_even, 'all': Pi_all_or_None, 'pur': Pi_pur}.

    Uses bounded process-local memory caches and dense-packed disk caches with exact
    RNG state preservation so cached and uncached runs are bitwise identical.
    """
    device = torch.device(device)
    cache_root = Path(cache_dir)
    zd_suffix = "" if zero_diag else "_keepdiag"
    backend = (
        (device.type, torch.version.cuda, torch.cuda.get_device_name(device))
        if device.type == "cuda"
        else device.type
    )

    # 1. Parity RWR operators (label-independent; shared across all splits)
    pi_odd = pi_even = pi_all = None
    parity_key = None
    parity_path = None
    mem_key = None

    if use_cache:
        key_tuple = (
            _V2_CACHE_VERSION,
            "parity",
            torch.__version__,
            backend,
            num_nodes,
            alpha,
            top_m,
        )
        if not zero_diag:
            key_tuple = (*key_tuple, "keepdiag")
        parity_key = cache_key(key_tuple, edge_index)
        mem_key = (parity_key, str(device))

        mem_entry = _PARITY_MEM_CACHE.get(mem_key)
        if mem_entry is not None and (not need_all or mem_entry["all"] is not None):
            _PARITY_MEM_CACHE.move_to_end(mem_key)
            pi_odd, pi_even, pi_all = (
                mem_entry["odd"],
                mem_entry["even"],
                mem_entry["all"],
            )
        else:
            parity_path = (
                cache_root
                / f"{dataset_name}_parity_a{alpha}_m{top_m}{zd_suffix}_{parity_key}.pt"
            )
            disk_entry = load_cache(parity_path)
            if disk_entry is not None and (
                not need_all or disk_entry.get("all") is not None
            ):
                pi_odd = unpack_sparse_coo(disk_entry["odd"], device)
                pi_even = unpack_sparse_coo(disk_entry["even"], device)
                pi_all = unpack_sparse_coo(disk_entry.get("all"), device)
                _put_lru(
                    _PARITY_MEM_CACHE,
                    mem_key,
                    {"odd": pi_odd, "even": pi_even, "all": pi_all},
                    _PARITY_MEM_LIMIT,
                )

    if pi_odd is None:
        pi_odd, pi_even, pi_all = compute_parity_rwr_topm(
            edge_index,
            num_nodes,
            alpha=alpha,
            top_m=top_m,
            zero_diag=zero_diag,
            need_all=need_all,
            device=device,
            show_progress=show_progress and num_nodes > 4096,
        )
        if use_cache:
            _put_lru(
                _PARITY_MEM_CACHE,
                mem_key,
                {"odd": pi_odd, "even": pi_even, "all": pi_all},
                _PARITY_MEM_LIMIT,
            )
            save_cache(
                parity_path,
                {
                    "odd": pack_sparse_coo(pi_odd),
                    "even": pack_sparse_coo(pi_even),
                    "all": pack_sparse_coo(pi_all),
                },
            )

    # 2. Soft-Purified RWR operator (split-dependent; reuses cached WarmupMLP h_sim)
    pi_pur = None
    pur_path = None
    if use_cache:
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        rng_states = [torch.get_rng_state()] + (
            [cuda_rng] if cuda_rng is not None else []
        )
        pur_key = cache_key(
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
            cache_root
            / f"{dataset_name}_sp{split_id}_t{temp}_{soft_mode}{zd_suffix}_{pur_key}.pt"
        )
        cached = load_cache(pur_path)
        if cached is not None:
            torch.set_rng_state(cached["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(cached["cuda_rng"], device)
            pi_pur = unpack_sparse_coo(cached["pur"], device)

    if pi_pur is None:
        h_sim = _get_or_train_warmup_features(
            x=x,
            y=y,
            tr_mask=tr_mask,
            split_id=split_id,
            backend=backend,
            cache_root=cache_root,
            use_cache=use_cache,
            device=device,
            show_progress=show_progress,
        )
        pi_pur = compute_soft_purified_rwr_topm(
            edge_index,
            h_sim,
            num_nodes,
            alpha=alpha,
            temp=temp,
            top_m=top_m,
            zero_diag=zero_diag,
            soft_mode=soft_mode,
            device=device,
            show_progress=show_progress and num_nodes > 4096,
        )
        if use_cache:
            save_cache(
                pur_path,
                {
                    "pur": pack_sparse_coo(pi_pur),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None
                    ),
                },
            )

    return {"odd": pi_odd, "even": pi_even, "all": pi_all, "pur": pi_pur}


# Backwards-compatible alias
get_or_build_v2_operators = get_or_build_operators
