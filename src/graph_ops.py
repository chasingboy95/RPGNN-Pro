"""Graph preprocessing, noise injection, adjacency normalization, and atomic disk cache."""

import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch_geometric.utils import (
    add_self_loops,
    coalesce,
    degree,
    remove_self_loops,
    to_undirected,
)

torch.sparse.check_sparse_tensor_invariants.disable()

# Kept identical to legacy cache format so existing cache_v2 artifacts remain valid.
_CACHE_VERSION = 1


def build_sym_norm_adj(
    edge_index: torch.Tensor,
    num_nodes: int,
    add_loops: bool = True,
    device=None,
) -> torch.Tensor:
    """Build symmetric normalized sparse adjacency D^{-1/2} A D^{-1/2}."""
    target_device = device if device is not None else edge_index.device
    ei = to_undirected(edge_index, num_nodes=num_nodes).to(target_device)
    if add_loops:
        ei, _ = add_self_loops(ei, num_nodes=num_nodes)
    else:
        ei, _ = remove_self_loops(ei)
    ei = coalesce(ei, num_nodes=num_nodes)

    if ei.size(1) == 0:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=target_device),
            torch.empty((0,), dtype=torch.float32, device=target_device),
            (num_nodes, num_nodes),
            device=target_device,
        ).coalesce()

    row, col = ei[0], ei[1]
    deg = degree(row, num_nodes=num_nodes, dtype=torch.float32).clamp(min=1.0)
    deg_inv_sqrt = deg.pow(-0.5)
    val = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return torch.sparse_coo_tensor(
        ei, val, (num_nodes, num_nodes), device=target_device
    ).coalesce()


def inject_random_noise_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    noise_ratio: float,
    seed: int = 42,
) -> torch.Tensor:
    """Inject round(noise_ratio * |E|) unique non-existing undirected noise edges.

    Deterministic per (seed, noise_ratio) with RNG seed = seed + round(noise_ratio * 1000).
    Returns a clean, undirected, self-loop-free, coalesced edge_index on the input device.
    """
    orig_device = edge_index.device
    ei_clean, _ = remove_self_loops(edge_index.detach().cpu())
    ei_clean = coalesce(to_undirected(ei_clean, num_nodes=num_nodes), num_nodes=num_nodes)
    if noise_ratio <= 0.0 or num_nodes < 2:
        return ei_clean.to(orig_device)

    src = ei_clean[0].numpy()
    dst = ei_clean[1].numpy()
    mask = src < dst
    u_exist = src[mask].astype(np.int64)
    v_exist = dst[mask].astype(np.int64)

    num_noise = int(round(noise_ratio * len(u_exist)))
    if num_noise <= 0:
        return ei_clean.to(orig_device)

    existing_codes = set((u_exist * num_nodes + v_exist).tolist())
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

    noise_u = torch.tensor(added_u, dtype=torch.long)
    noise_v = torch.tensor(added_v, dtype=torch.long)
    noise_edges = torch.stack(
        [torch.cat([noise_u, noise_v]), torch.cat([noise_v, noise_u])], dim=0
    )
    noisy_ei = coalesce(
        torch.cat([ei_clean, noise_edges], dim=1), num_nodes=num_nodes
    )
    return noisy_ei.to(orig_device)


def pack_sparse_coo(t: torch.Tensor) -> dict:
    """Serialize a sparse COO tensor as plain dense tensors to avoid O(nnz) load validation."""
    if t is None:
        return None
    t = t.detach().cpu().coalesce()
    return {
        "indices": t.indices().contiguous(),
        "values": t.values().contiguous(),
        "size": tuple(t.size()),
    }


def unpack_sparse_coo(obj, device) -> torch.Tensor:
    """Reconstruct a coalesced sparse COO tensor on `device` (supports legacy sparse format)."""
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.to(device).coalesce()
    return torch.sparse_coo_tensor(
        obj["indices"].to(device),
        obj["values"].to(device),
        obj["size"],
        device=device,
    ).coalesce()


def cache_key(settings, *tensors) -> str:
    """Stable SHA-256 cache key over settings metadata and tensor contents."""
    digest = hashlib.sha256(repr((_CACHE_VERSION, settings)).encode())
    for tensor in tensors:
        tensor = tensor.detach().cpu().contiguous()
        digest.update(repr((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def load_cache(path: Path):
    """Load cached tensor dict safely, returning None on miss or corruption."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (FileNotFoundError, EOFError, RuntimeError, pickle.UnpicklingError):
        return None


def save_cache(path: Path, payload) -> None:
    """Atomically save cache payload to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temp_path = Path(f.name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
