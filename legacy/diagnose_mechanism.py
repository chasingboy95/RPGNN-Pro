import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*torch\.jit\.script.*is deprecated.*",
    category=FutureWarning,
)

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.utils import degree

from src.data import generate_splits, get_dataset
from legacy.pruning_rwr import (
    compute_edge_cosine,
    get_warmup_features,
    prune_edges_one_step,
)


def edge_stats(edge_index, y, num_nodes):
    if edge_index.size(1) == 0:
        return 0, 0.0, 0, 0, 1.0
    mask_u = edge_index[0] < edge_index[1]
    u_ei = edge_index[:, mask_u]
    same = y[u_ei[0]] == y[u_ei[1]]
    n_homo = int(same.sum().item())
    n_hete = int((~same).sum().item())
    total = n_homo + n_hete
    h_ratio = n_homo / max(1, total)
    deg = degree(edge_index[0], num_nodes=num_nodes)
    iso_ratio = float((deg == 0).float().mean().item())
    return total, h_ratio, n_homo, n_hete, iso_ratio


def run_diagnosis(dataset_name: str, K: int = 4, rule: str = "or"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, _, _ = get_dataset(dataset_name)
    splits = generate_splits(data.y, num_splits=1, seed=42)
    train_mask, val_mask, _ = splits[0]

    x, y, ei = data.x.to(device), data.y.to(device), data.edge_index.to(device)
    mask_u = ei[0] < ei[1]
    u_ei = ei[:, mask_u]
    labels_edge = (y[u_ei[0]] == y[u_ei[1]]).long().cpu().numpy()

    # 1. 对比原始特征 X vs MLP 预热特征 H_mlp 的边区分 AUROC
    sim_raw = compute_edge_cosine(u_ei, x).cpu().numpy()
    h_mlp = get_warmup_features(
        x, y, train_mask, val_mask, device=device, show_progress=True
    )
    sim_mlp = compute_edge_cosine(u_ei, h_mlp).cpu().numpy()

    auroc_raw = roc_auc_score(labels_edge, sim_raw)
    auroc_mlp = roc_auc_score(labels_edge, sim_mlp)

    print(
        f"\n==================== {dataset_name.upper()} (rule={rule}) ===================="
    )
    print(f"[Edge AUROC] Raw X: {auroc_raw:.4f}  |  MLP-Warmed H: {auroc_mlp:.4f}")
    print(
        f"{'Round':<6} | {'Edges%':<8} | {'Homophily':<10} | {'HomoDel(a)':<11} | {'HeteDel(b)':<11} | {'b > a?':<6} | {'Isolated%'}"
    )
    print("-" * 78)

    curr_ei = ei
    init_total, init_h, init_homo, init_hete, init_iso = edge_stats(
        curr_ei, y, data.num_nodes
    )
    print(
        f"{'k=0':<6} | {'100.0%':<8} | {init_h:<10.4f} | {'0.00%':<11} | {'0.00%':<11} | {'-':<6} | {init_iso * 100:.2f}%"
    )

    for k in range(1, K + 1):
        curr_ei = prune_edges_one_step(
            curr_ei, h_mlp, data.num_nodes, mode="prob", rule=rule
        )
        tot, h_k, n_homo, n_hete, iso = edge_stats(curr_ei, y, data.num_nodes)
        a_k = 1.0 - (n_homo / max(1, init_homo))
        b_k = 1.0 - (n_hete / max(1, init_hete))
        flag = "YES" if b_k > a_k else "NO"
        print(
            f"k={k:<4} | {tot / init_total * 100:>6.1f}%  | {h_k:<10.4f} | {a_k * 100:>9.2f}%  | {b_k * 100:>9.2f}%  | {flag:<6} | {iso * 100:.2f}%"
        )


if __name__ == "__main__":
    datasets = ["texas", "wisconsin", "actor", "cora"]
    for idx, ds in enumerate(datasets, start=1):
        print(f"\n>>> [{idx}/{len(datasets)}] Diagnosing {ds.upper()}...", flush=True)
        run_diagnosis(ds, K=4, rule="or")
