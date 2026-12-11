"""KBS Phase-2 Supplementary Experiments for ParityGNN.

Directly addresses the remaining high-ROI reviewer requests from the 4-reviewer blind audit:
  1. [appnp_and_classic]
       - Fixes APPNP propagation edge-dropout bug (dropout=0.0 inside PyGAPPNP, keeping
         MLP feature dropout = hp["dropout"]) across all 11 datasets.
       - Completes GCN+Res+LN and GraphSAGE+Res+LN on the 4 Classic Heterophilic graphs
         (Texas, Cornell, Wisconsin, Actor) to eliminate all dashes in Table 1.
  2. [modern_sota]
       - Evaluates 3 strong spectral & modern heterophilic baselines across all 11 datasets
         under the exact unified 10-split protocol:
           * BernNet (He et al., NeurIPS 2021)
           * JacobiConv (Wang & Zhang, ICML 2022)
           * OrderedGNN (Song et al., ICLR 2023)
  3. [adversarial_robustness]
       - Evaluates structured adversarial topology attacks (DICE & Surrogate Grad-Edge)
         at 20% and 40% perturbation budgets on Roman-Empire and Cora, comparing
         ParityGNN (Full, Soft-Parity Only, Soft-Parity + Raw) against H2GCN-Lite,
         GNNGuard, and GCN-Jaccard (Wu et al., IJCAI 2019).
  4. [low_label_stress]
       - Evaluates Stage-1 Warmup MLP behavior under label scarcity (5%, 10%, 20%, 48%
         stratified training ratios, 10 splits each) on Roman-Empire and Cora, comparing
         ParityGNN (Full), ParityGNN (w/o Soft-Purified), Soft-Parity Only, and MLP.
  5. [efficiency_modern]
       - Profiles cold-start precomp time, online training time, parameter count, and
         peak GPU memory for BernNet, JacobiConv, and OrderedGNN on Roman-Empire,
         Amazon-Ratings, and Tolokers.

Usage:
  python -u -m experiments.run_kbs_phase2 --tasks all
  python -u -m experiments.run_kbs_phase2 --tasks appnp_and_classic modern_sota
"""

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon
from torch_geometric.nn import APPNP as PyGAPPNP
from torch_geometric.nn import GCNConv
from torch_geometric.utils import coalesce, degree, remove_self_loops, to_undirected

from experiments.run_kbs_revision import (
    GCNResLN,
    SAGEResLN,
    build_weighted_parity_rwr,
)
from src.baselines import GCN, MLP, GNNGuard, H2GCNLite
from src.config import ALL_DATASETS, CLASSIC_HETERO, get_hparams, is_binary_dataset
from src.data import generate_splits, get_dataset, get_splits
from src.engine import (
    count_params,
    get_peak_mem_mb,
    reset_mem_stats,
    set_seed,
    sync_device,
    train_and_eval,
)
from src.graph_ops import build_sym_norm_adj
from src.model import ParityGNN
from src.operators import (
    compute_edge_cosine,
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


# ---------------------------------------------------------------------------
# 1. Fixed APPNP + 2021-2023 Strong Spectral / Heterophilic / Defense Models
# ---------------------------------------------------------------------------
class APPNPFixed(nn.Module):
    """APPNP (Klicpera et al., ICLR 2019) with MLP dropout only (no per-hop edge drop)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        K: int = 10,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.prop = PyGAPPNP(K=K, alpha=alpha, dropout=0.0)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        return self.prop(h, edge_index)


class BernNet(nn.Module):
    """BernNet (He et al., NeurIPS 2021): K-order Bernstein polynomial spectral filter."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        K: int = 10,
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.K = K
        self.theta = nn.Parameter(torch.ones(K + 1))

    def _bern_propagate(
        self, h: torch.Tensor, adj_no_loop: torch.Tensor
    ) -> torch.Tensor:
        # L = I - A_hat has spectrum in [0, 2].
        # Let L_half = 0.5 * (I - A_hat), M_half = 0.5 * (I + A_hat).
        # Bernstein basis: sum_{k=0}^K theta_k * C(K, k) * M_half^{K-k} * L_half^k * h.
        K = self.K
        tmp = [h]
        curr = h
        for _ in range(K):
            curr = 0.5 * (curr - torch.sparse.mm(adj_no_loop, curr))
            tmp.append(curr)

        out = torch.zeros_like(h)
        for k in range(K + 1):
            term = tmp[k]
            for _ in range(K - k):
                term = 0.5 * (term + torch.sparse.mm(adj_no_loop, term))
            coeff = math.comb(K, k) * self.theta[k]
            out = out + coeff * term
        return out

    def forward(self, x: torch.Tensor, adj_no_loop: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        return self._bern_propagate(h, adj_no_loop)


class JacobiConv(nn.Module):
    """JacobiConv (Wang & Zhang, ICML 2022): channel-wise orthogonal Jacobi polynomial GNN."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        K: int = 10,
        a: float = 1.0,
        b: float = 1.0,
    ):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.lin_out = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.K = K
        self.a = a
        self.b = b
        # Channel-wise polynomial coefficients initialized with decaying weights.
        init_w = torch.zeros(K + 1, hidden_dim)
        init_w[0] = 1.0
        self.alphas = nn.Parameter(init_w)

    def forward(self, x: torch.Tensor, adj_no_loop: torch.Tensor) -> torch.Tensor:
        h0 = F.dropout(x, p=self.dropout, training=self.training)
        h0 = F.relu(self.lin_in(h0))

        a, b = self.a, self.b
        bases = [h0]
        if self.K >= 1:
            p1 = 0.5 * (a - b) * h0 + 0.5 * (a + b + 2.0) * torch.sparse.mm(
                adj_no_loop, h0
            )
            bases.append(p1)
        for k in range(2, self.K + 1):
            denom = 2.0 * k * (k + a + b) * (2.0 * k + a + b - 2.0)
            c1 = (2.0 * k + a + b - 1.0) * (a * a - b * b) / denom
            c2 = (
                (2.0 * k + a + b - 1.0)
                * (2.0 * k + a + b)
                * (2.0 * k + a + b - 2.0)
                / denom
            )
            c3 = 2.0 * (k + a - 1.0) * (k + b - 1.0) * (2.0 * k + a + b) / denom
            pk = (
                c1 * bases[-1]
                + c2 * torch.sparse.mm(adj_no_loop, bases[-1])
                - c3 * bases[-2]
            )
            bases.append(pk)

        out = torch.zeros_like(h0)
        for k, bk in enumerate(bases):
            out = out + bk * self.alphas[k].unsqueeze(0)
        out = self.norm(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return self.lin_out(out)


class OrderedGNNLayer(nn.Module):
    """Single ordered message-passing layer with cumax rooted-tree gating."""

    def __init__(self, hidden_dim: int, chunk_size: int = 8, dropout: float = 0.5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.chunk_size = min(chunk_size, hidden_dim)
        self.num_chunks = hidden_dim // self.chunk_size
        self.gate_lin = nn.Linear(hidden_dim * 2, self.num_chunks)
        self.msg_lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = dropout

    def forward(self, h: torch.Tensor, adj_no_loop: torch.Tensor) -> torch.Tensor:
        m = torch.sparse.mm(adj_no_loop, h)
        m_trans = F.relu(
            self.msg_lin(F.dropout(m, p=self.dropout, training=self.training))
        )
        # Rooted-tree ordered split gate (cumax = cumsum(softmax)).
        gate_logits = self.gate_lin(torch.cat([h, m_trans], dim=-1))
        g_chunks = torch.cumsum(F.softmax(gate_logits, dim=-1), dim=-1)
        g = g_chunks.repeat_interleave(self.chunk_size, dim=-1)
        if g.size(-1) < self.hidden_dim:
            pad = torch.ones(
                (g.size(0), self.hidden_dim - g.size(-1)),
                device=g.device,
                dtype=g.dtype,
            )
            g = torch.cat([g, pad], dim=-1)
        h_next = g * h + (1.0 - g) * m_trans
        return self.norm(h_next)


class OrderedGNN(nn.Module):
    """OrderedGNN (Song et al., ICLR 2023): ordered rooted-tree message passing."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        num_layers: int = 4,
        chunk_size: int = 8,
    ):
        super().__init__()
        self.dropout = dropout
        self.enc = nn.Linear(in_dim, hidden_dim)
        self.enc_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [
                OrderedGNNLayer(hidden_dim, chunk_size=chunk_size, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_no_loop: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.enc_norm(self.enc(h)))
        for layer in self.layers:
            h = layer(h, adj_no_loop)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


class GCNJaccard(nn.Module):
    """GCN-Jaccard defense (Wu et al., IJCAI 2019): similarity-based edge pruning + GCN."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        threshold: float = 0.01,
    ):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim, cached=False)
        self.conv2 = GCNConv(hidden_dim, out_dim, cached=False)
        self.dropout = dropout
        self.threshold = threshold
        self._cached_key = None
        self._pruned_ei = None

    @torch.no_grad()
    def _prune_edges(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        key = (id(x), x._version, id(edge_index), edge_index._version, x.device)
        if self._cached_key == key and self._pruned_ei is not None:
            return self._pruned_ei

        row, col = edge_index[0], edge_index[1]
        is_nonneg = bool((x.min() >= 0.0).item())
        if is_nonneg:
            # Binary / bag-of-words Jaccard similarity (e.g. Cora).
            xb = (x > 0).float()
            inter = (xb[row] * xb[col]).sum(dim=-1)
            union = ((xb[row] + xb[col]) > 0).float().sum(dim=-1).clamp(min=1.0)
            sim = inter / union
            thr = self.threshold
        else:
            # Continuous dense features (e.g. Roman-Empire): cosine similarity fallback.
            xn = F.normalize(x, p=2, dim=-1, eps=1e-8)
            sim = (xn[row] * xn[col]).sum(dim=-1)
            thr = max(self.threshold, 0.10)

        keep = sim >= thr
        pruned_ei = edge_index[:, keep]
        self._cached_key = key
        self._pruned_ei = pruned_ei
        return pruned_ei

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        pruned_ei = self._prune_edges(x, edge_index)
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.conv1(h, pruned_ei))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, pruned_ei)


# ---------------------------------------------------------------------------
# 2. Structured Adversarial Topology Attacks (DICE & Surrogate Grad-Edge)
# ---------------------------------------------------------------------------
def inject_dice_attack(
    edge_index: torch.Tensor,
    y: torch.Tensor,
    num_nodes: int,
    budget_ratio: float,
    seed: int = 42,
) -> torch.Tensor:
    """DICE attack (Waniek et al., 2018): Delete Internally, Connect Externally.

    Perturbs round(budget_ratio * |E|) undirected edges: half deletions of same-class
    edges (capped by available same-class edges), remainder additions of cross-class edges.
    """
    orig_device = edge_index.device
    ei_clean, _ = remove_self_loops(edge_index.detach().cpu())
    ei_clean = coalesce(
        to_undirected(ei_clean, num_nodes=num_nodes), num_nodes=num_nodes
    )
    if budget_ratio <= 0.0 or num_nodes < 2:
        return ei_clean.to(orig_device)

    src = ei_clean[0].numpy()
    dst = ei_clean[1].numpy()
    mask_u = src < dst
    u_all = src[mask_u].astype(np.int64)
    v_all = dst[mask_u].astype(np.int64)
    y_np = y.detach().cpu().numpy()

    total_budget = int(round(budget_ratio * len(u_all)))
    if total_budget <= 0:
        return ei_clean.to(orig_device)

    rng = np.random.default_rng(seed + int(round(budget_ratio * 1000)) + 101)
    same_idx = np.where(y_np[u_all] == y_np[v_all])[0]
    n_del = min(total_budget // 2, len(same_idx))
    n_add = total_budget - n_del

    keep_mask = np.ones(len(u_all), dtype=bool)
    if n_del > 0:
        del_chosen = rng.choice(same_idx, size=n_del, replace=False)
        keep_mask[del_chosen] = False

    u_keep = u_all[keep_mask]
    v_keep = v_all[keep_mask]
    existing_codes = set((u_keep * num_nodes + v_keep).tolist())
    # Also avoid re-adding deleted edges
    orig_codes = set((u_all * num_nodes + v_all).tolist())
    blocked_codes = existing_codes | orig_codes

    added_u, added_v = [], []
    added_codes = set()
    batch = max(2048, n_add * 4)
    while len(added_u) < n_add:
        a = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        b = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        valid = (a != b) & (y_np[a] != y_np[b])
        if not np.any(valid):
            break
        lo = np.minimum(a[valid], b[valid])
        hi = np.maximum(a[valid], b[valid])
        codes = lo * num_nodes + hi
        for u, v, c in zip(lo.tolist(), hi.tolist(), codes.tolist()):
            if c not in blocked_codes and c not in added_codes:
                added_codes.add(c)
                added_u.append(u)
                added_v.append(v)
                if len(added_u) == n_add:
                    break

    u_final = np.concatenate([u_keep, np.array(added_u, dtype=np.int64)])
    v_final = np.concatenate([v_keep, np.array(added_v, dtype=np.int64)])
    u_t = torch.tensor(u_final, dtype=torch.long)
    v_t = torch.tensor(v_final, dtype=torch.long)
    out_ei = torch.stack([torch.cat([u_t, v_t]), torch.cat([v_t, u_t])], dim=0)
    out_ei = coalesce(out_ei, num_nodes=num_nodes)
    return out_ei.to(orig_device)


def inject_surrogate_grad_edge_attack(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    num_nodes: int,
    budget_ratio: float,
    seed: int = 42,
    device: str = "cpu",
) -> torch.Tensor:
    """Surrogate Margin-Guided Structural Poisoning Attack (Grad-Edge).

    Trains a clean 2-layer GCN surrogate on `train_mask`, ranks unlabeled nodes by
    prediction margin vulnerability, and injects `round(budget_ratio * |E|)` undirected
    edges linking vulnerable nodes to high-degree nodes with maximally opposing predicted
    class distributions (minimizing p_u^T p_v).
    """
    orig_device = edge_index.device
    ei_clean, _ = remove_self_loops(edge_index.detach().cpu())
    ei_clean = coalesce(
        to_undirected(ei_clean, num_nodes=num_nodes), num_nodes=num_nodes
    )
    if budget_ratio <= 0.0 or num_nodes < 2:
        return ei_clean.to(orig_device)

    src = ei_clean[0].numpy()
    dst = ei_clean[1].numpy()
    mask_u = src < dst
    u_all = src[mask_u].astype(np.int64)
    v_all = dst[mask_u].astype(np.int64)
    target_new = int(round(budget_ratio * len(u_all)))
    if target_new <= 0:
        return ei_clean.to(orig_device)

    # Train lightweight clean GCN surrogate on train_mask only (no test-label leakage).
    set_seed(seed + 505)
    num_classes = int(y.max().item()) + 1
    surr = GCN(x.size(1), 64, num_classes, dropout=0.5).to(device)
    x_dev = x.to(device)
    ei_dev = ei_clean.to(device)
    y_dev = y.to(device)
    tr_dev = train_mask.to(device)
    opt = torch.optim.Adam(surr.parameters(), lr=0.01, weight_decay=5e-4)
    surr.train()
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        out = surr(x_dev, ei_dev)
        loss = F.cross_entropy(out[tr_dev], y_dev[tr_dev])
        loss.backward()
        opt.step()

    surr.eval()
    with torch.inference_mode():
        probs = F.softmax(surr(x_dev, ei_dev), dim=-1).cpu()

    top2 = torch.topk(probs, k=min(2, num_classes), dim=-1).values
    margin = top2[:, 0] - (top2[:, 1] if num_classes > 1 else 0.0)
    # Prioritize vulnerable non-train nodes (small margin) and high-degree opposing hubs.
    deg = degree(ei_clean[0], num_nodes=num_nodes, dtype=torch.float32)
    pred_cls = probs.argmax(dim=-1).numpy()

    unlabeled_idx = (
        (~train_mask.detach().cpu()).nonzero(as_tuple=False).view(-1).numpy()
    )
    vuln_order = unlabeled_idx[np.argsort(margin[unlabeled_idx].numpy())]

    # Pre-rank hub pool per predicted class by degree * confidence.
    hub_score = (deg * top2[:, 0]).numpy()
    cls_hubs = {}
    for c in range(num_classes):
        idx_c = np.where(pred_cls == c)[0]
        if len(idx_c) > 0:
            order_c = idx_c[np.argsort(-hub_score[idx_c])]
            cls_hubs[c] = order_c[: max(64, int(len(order_c) * 0.25))]

    existing_codes = set((u_all * num_nodes + v_all).tolist())
    added_codes = set()
    added_u, added_v = [], []
    probs_np = probs.numpy()
    rng = np.random.default_rng(seed + int(round(budget_ratio * 1000)) + 909)

    # Round-robin across vulnerable nodes, connecting each to lowest-prob opposing class hub.
    ptr = 0
    max_rounds = target_new * 10
    steps = 0
    while len(added_u) < target_new and steps < max_rounds:
        u = int(vuln_order[ptr % len(vuln_order)])
        ptr += 1
        steps += 1
        # Pick opposing class with minimal predicted probability for u.
        opp_cls = int(np.argmin(probs_np[u]))
        pool = cls_hubs.get(opp_cls, None)
        if pool is None or len(pool) == 0:
            v = int(rng.integers(0, num_nodes))
        else:
            v = int(pool[rng.integers(0, len(pool))])
        if u == v:
            continue
        lo, hi = (u, v) if u < v else (v, u)
        code = lo * num_nodes + hi
        if code not in existing_codes and code not in added_codes:
            added_codes.add(code)
            added_u.append(lo)
            added_v.append(hi)

    noise_u = torch.tensor(added_u, dtype=torch.long)
    noise_v = torch.tensor(added_v, dtype=torch.long)
    noise_edges = torch.stack(
        [torch.cat([noise_u, noise_v]), torch.cat([noise_v, noise_u])], dim=0
    )
    out_ei = coalesce(torch.cat([ei_clean, noise_edges], dim=1), num_nodes=num_nodes)
    return out_ei.to(orig_device)


# ---------------------------------------------------------------------------
# Helper: Build ParityGNN Soft-Parity & Full Operators on Arbitrary Edge Index
# ---------------------------------------------------------------------------
def _build_parity_ops_for_split(
    ds: str,
    sid: int,
    ei_cur: torch.Tensor,
    data,
    tr_m: torch.Tensor,
    hp: dict,
    device: str,
    seed: int,
):
    odd_raw, even_raw, _ = compute_parity_rwr_topm(
        ei_cur,
        data.num_nodes,
        alpha=hp["alpha"],
        num_iters=10,
        top_m=hp["top_m"],
        zero_diag=True,
        device=device,
    )
    set_seed(seed + sid)
    h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
    cos_sim = compute_edge_cosine(ei_cur.to(device), h_warm)
    soft_w = torch.sigmoid((cos_sim - cos_sim.mean()) / hp["temp"]).clamp(min=1e-4)
    pur_op = compute_soft_purified_rwr_topm(
        ei_cur,
        h_warm,
        data.num_nodes,
        alpha=hp["alpha"],
        temp=hp["temp"],
        num_iters=10,
        top_m=hp["top_m"],
        zero_diag=True,
        soft_mode="soft",
        device=device,
    )
    sp_odd, sp_even = build_weighted_parity_rwr(
        ei_cur,
        data.num_nodes,
        edge_weight=soft_w,
        alpha=hp["alpha"],
        num_iters=10,
        top_m=hp["top_m"],
        zero_diag=True,
        device=device,
    )
    return odd_raw, even_raw, pur_op, sp_odd, sp_even


def _paired_pvals(a: List[float], b: List[float]) -> Tuple[float, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if np.allclose(arr_a, arr_b):
        return 1.0, 1.0
    _, p_t = ttest_rel(arr_a, arr_b)
    try:
        _, p_w = wilcoxon(arr_a, arr_b)
    except ValueError:
        p_w = 1.0
    return float(p_t), float(p_w)


# ---------------------------------------------------------------------------
# Task 1: APPNP Fix (All 11 Datasets) + Classic 4 for GCN+Res+LN & SAGE+Res+LN
# ---------------------------------------------------------------------------
def run_task_appnp_and_classic(args, device: str):
    datasets = args.datasets or list(ALL_DATASETS)
    out_csv = "results/rev2_appnp_and_classic.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y, ei = data.x.to(device), data.y.to(device), data.edge_index.to(device)

        builders = {
            "APPNP": lambda: APPNPFixed(
                in_dim,
                hp["hidden"],
                out_dim,
                dropout=hp["dropout"],
                K=10,
                alpha=hp["alpha"],
            )
        }
        if ds.lower() in CLASSIC_HETERO:
            builders["GCN+Res+LN"] = lambda: GCNResLN(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], num_layers=2
            )
            builders["GraphSAGE+Res+LN"] = lambda: SAGEResLN(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], num_layers=2
            )

        for mname, fn in builders.items():
            sc_list, t_list = [], []
            reset_mem_stats(device)
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                model = fn().to(device)
                sc, ts = train_and_eval(
                    model,
                    lambda: model(x, ei),
                    y,
                    tr_m.to(device),
                    va_m.to(device),
                    te_m.to(device),
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                sc_list.append(sc)
                t_list.append(ts)
            mem = get_peak_mem_mb(device)
            print(
                f"[appnp_classic] {ds:14s} | {mname:18s}: {np.mean(sc_list):6.2f} ± "
                f"{np.std(sc_list):.2f}% | {np.mean(t_list):.2f}s | {mem:.1f} MB"
            )
            rows.append(
                {
                    "dataset": ds,
                    "model": mname,
                    "mean": round(float(np.mean(sc_list)), 4),
                    "std": round(float(np.std(sc_list)), 4),
                    "avg_train_s": round(float(np.mean(t_list)), 3),
                    "peak_mem_mb": mem,
                    "splits": ";".join(f"{v:.4f}" for v in sc_list),
                }
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 2: Modern Spectral & Heterophilic Baselines (BernNet, JacobiConv, OrderedGNN)
# ---------------------------------------------------------------------------
def run_task_modern_sota(args, device: str):
    datasets = args.datasets or list(ALL_DATASETS)
    out_csv = "results/rev2_modern_sota.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)
        adj_no_loop = build_sym_norm_adj(
            data.edge_index, data.num_nodes, add_loops=False, device=device
        )

        builders = {
            "BernNet": lambda: BernNet(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], K=10
            ),
            "JacobiConv": lambda: JacobiConv(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], K=10
            ),
            "OrderedGNN": lambda: OrderedGNN(
                in_dim,
                hp["hidden"],
                out_dim,
                dropout=hp["dropout"],
                num_layers=4,
                chunk_size=8,
            ),
        }

        for mname, fn in builders.items():
            sc_list, t_list = [], []
            reset_mem_stats(device)
            n_params = 0
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                model = fn().to(device)
                if sid == 0:
                    n_params = count_params(model)
                sc, ts = train_and_eval(
                    model,
                    lambda: model(x, adj_no_loop),
                    y,
                    tr_m.to(device),
                    va_m.to(device),
                    te_m.to(device),
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                sc_list.append(sc)
                t_list.append(ts)
            mem = get_peak_mem_mb(device)
            print(
                f"[modern_sota] {ds:14s} | {mname:12s}: {np.mean(sc_list):6.2f} ± "
                f"{np.std(sc_list):.2f}% | {np.mean(t_list):.2f}s | {mem:.1f} MB | {n_params} params"
            )
            rows.append(
                {
                    "dataset": ds,
                    "model": mname,
                    "mean": round(float(np.mean(sc_list)), 4),
                    "std": round(float(np.std(sc_list)), 4),
                    "avg_train_s": round(float(np.mean(t_list)), 3),
                    "peak_mem_mb": mem,
                    "params": n_params,
                    "splits": ";".join(f"{v:.4f}" for v in sc_list),
                }
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 3: Structured Adversarial Robustness (DICE & Surrogate Grad-Edge)
# ---------------------------------------------------------------------------
def run_task_adversarial(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    out_csv = "results/rev2_adversarial_robustness.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    settings = [
        ("dice", 0.20),
        ("dice", 0.40),
        ("grad_edge", 0.20),
        ("grad_edge", 0.40),
    ]

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)

        for attack, budget in settings:
            model_names = [
                "ParityGNN (Full)",
                "ParityGNN (Soft-Parity Only)",
                "ParityGNN (Soft-Parity + Raw)",
                "H2GCN-Lite",
                "GNNGuard",
                "GCN-Jaccard",
            ]
            scores = {m: [] for m in model_names}

            # For DICE, perturbation is split-independent (uses true labels as standard white-box DICE).
            ei_dice = None
            if attack == "dice":
                ei_dice = inject_dice_attack(
                    data.edge_index, data.y, data.num_nodes, budget, seed=args.seed
                )

            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                if attack == "dice":
                    ei_adv = ei_dice
                else:
                    ei_adv = inject_surrogate_grad_edge_attack(
                        data.x,
                        data.edge_index,
                        data.y,
                        tr_m,
                        data.num_nodes,
                        budget,
                        seed=args.seed + sid,
                        device=device,
                    )

                ei_adv_dev = ei_adv.to(device)
                adj_no_loop = build_sym_norm_adj(
                    ei_adv, data.num_nodes, add_loops=False, device=device
                )
                odd_raw, even_raw, pur_op, sp_odd, sp_even = (
                    _build_parity_ops_for_split(
                        ds, sid, ei_adv, data, tr_m, hp, device, args.seed
                    )
                )

                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

                # ParityGNN variants
                p_variants = {
                    "ParityGNN (Full)": [odd_raw, even_raw, pur_op],
                    "ParityGNN (Soft-Parity Only)": [sp_odd, sp_even],
                    "ParityGNN (Soft-Parity + Raw)": [
                        odd_raw,
                        even_raw,
                        sp_odd,
                        sp_even,
                    ],
                }
                for mname, ops in p_variants.items():
                    set_seed(args.seed + sid)
                    m = ParityGNN(
                        in_dim,
                        hp["hidden"],
                        out_dim,
                        num_ops=len(ops),
                        dropout=hp["dropout"],
                    ).to(device)
                    sc, _ = train_and_eval(
                        m,
                        lambda m=m, ops=ops: m(x, ops),
                        y,
                        tr_d,
                        va_d,
                        te_d,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                        is_binary=is_bin,
                    )
                    scores[mname].append(sc)

                # H2GCN-Lite
                set_seed(args.seed + sid)
                m_h2 = H2GCNLite(
                    in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]
                ).to(device)
                sc, _ = train_and_eval(
                    m_h2,
                    lambda: m_h2(x, adj_no_loop),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["H2GCN-Lite"].append(sc)

                # GNNGuard
                set_seed(args.seed + sid)
                m_gg = GNNGuard(
                    in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]
                ).to(device)
                sc, _ = train_and_eval(
                    m_gg,
                    lambda: m_gg(x, ei_adv_dev),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["GNNGuard"].append(sc)

                # GCN-Jaccard
                set_seed(args.seed + sid)
                m_gj = GCNJaccard(
                    in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], threshold=0.01
                ).to(device)
                sc, _ = train_and_eval(
                    m_gj,
                    lambda: m_gj(x, ei_adv_dev),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["GCN-Jaccard"].append(sc)

            for mname in model_names:
                vals = scores[mname]
                print(
                    f"[adv] {ds:12s} | {attack:9s} {int(budget * 100):2d}% | "
                    f"{mname:29s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%"
                )
                rows.append(
                    {
                        "dataset": ds,
                        "attack": attack,
                        "budget_ratio": budget,
                        "model": mname,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "splits": ";".join(f"{v:.4f}" for v in vals),
                    }
                )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 4: Low-Label Stress Test (Warmup MLP Robustness under Label Scarcity)
# ---------------------------------------------------------------------------
def run_task_low_label(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    ratios = [0.05, 0.10, 0.20, 0.48]
    out_csv = "results/rev2_low_label_stress.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        x, y = data.x.to(device), data.y.to(device)

        # Raw parity operators depend only on topology (computed once per dataset).
        odd_raw, even_raw, _ = compute_parity_rwr_topm(
            data.edge_index,
            data.num_nodes,
            alpha=hp["alpha"],
            num_iters=10,
            top_m=hp["top_m"],
            zero_diag=True,
            device=device,
        )

        for tr_ratio in ratios:
            val_ratio = 0.20 if tr_ratio < 0.48 else 0.32
            splits = generate_splits(
                data.y,
                num_splits=args.num_splits,
                train_ratio=tr_ratio,
                val_ratio=val_ratio,
                seed=args.seed,
            )
            variants = [
                "MLP",
                "w/o Soft-Purified",
                "ParityGNN (Full)",
                "Soft-Parity Only",
            ]
            scores = {v: [] for v in variants}

            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
                cos_sim = compute_edge_cosine(data.edge_index.to(device), h_warm)
                soft_w = torch.sigmoid((cos_sim - cos_sim.mean()) / hp["temp"]).clamp(
                    min=1e-4
                )
                pur_op = compute_soft_purified_rwr_topm(
                    data.edge_index,
                    h_warm,
                    data.num_nodes,
                    alpha=hp["alpha"],
                    temp=hp["temp"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    soft_mode="soft",
                    device=device,
                )
                sp_odd, sp_even = build_weighted_parity_rwr(
                    data.edge_index,
                    data.num_nodes,
                    edge_weight=soft_w,
                    alpha=hp["alpha"],
                    num_iters=10,
                    top_m=hp["top_m"],
                    zero_diag=True,
                    device=device,
                )
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

                # MLP
                set_seed(args.seed + sid)
                m_mlp = MLP(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]).to(
                    device
                )
                sc, _ = train_and_eval(
                    m_mlp,
                    lambda: m_mlp(x),
                    y,
                    tr_d,
                    va_d,
                    te_d,
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                scores["MLP"].append(sc)

                for vname, ops in {
                    "w/o Soft-Purified": [odd_raw, even_raw],
                    "ParityGNN (Full)": [odd_raw, even_raw, pur_op],
                    "Soft-Parity Only": [sp_odd, sp_even],
                }.items():
                    set_seed(args.seed + sid)
                    m = ParityGNN(
                        in_dim,
                        hp["hidden"],
                        out_dim,
                        num_ops=len(ops),
                        dropout=hp["dropout"],
                    ).to(device)
                    sc, _ = train_and_eval(
                        m,
                        lambda m=m, ops=ops: m(x, ops),
                        y,
                        tr_d,
                        va_d,
                        te_d,
                        lr=hp["lr"],
                        wd=hp["wd"],
                        epochs=args.epochs,
                        is_binary=is_bin,
                    )
                    scores[vname].append(sc)

            base = scores["w/o Soft-Purified"]
            for vname in variants:
                vals = scores[vname]
                p_t, p_w = (
                    (1.0, 1.0)
                    if vname in ("MLP", "w/o Soft-Purified")
                    else _paired_pvals(vals, base)
                )
                print(
                    f"[low_label] {ds:12s} | train={int(tr_ratio * 100):2d}% | "
                    f"{vname:18s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}% "
                    f"(p_t={p_t:.3f})"
                )
                rows.append(
                    {
                        "dataset": ds,
                        "train_ratio": tr_ratio,
                        "variant": vname,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "p_ttest_vs_no_pur": round(p_t, 6),
                        "p_wilcoxon_vs_no_pur": round(p_w, 6),
                        "splits": ";".join(f"{v:.4f}" for v in vals),
                    }
                )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 5: Cold-Start Efficiency Profile for Modern Baselines
# ---------------------------------------------------------------------------
def run_task_efficiency_modern(args, device: str):
    datasets = args.datasets or ["roman-empire", "amazon-ratings", "tolokers"]
    out_csv = "results/rev2_efficiency_modern.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=3, seed=args.seed)
        x, y = data.x.to(device), data.y.to(device)

        builders = {
            "BernNet": lambda: BernNet(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], K=10
            ),
            "JacobiConv": lambda: JacobiConv(
                in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], K=10
            ),
            "OrderedGNN": lambda: OrderedGNN(
                in_dim,
                hp["hidden"],
                out_dim,
                dropout=hp["dropout"],
                num_layers=4,
                chunk_size=8,
            ),
        }

        for mname, fn in builders.items():
            reset_mem_stats(device)
            t0 = time.perf_counter()
            adj_no_loop = build_sym_norm_adj(
                data.edge_index, data.num_nodes, add_loops=False, device=device
            )
            sync_device(device)
            prep_s = time.perf_counter() - t0

            t_list = []
            n_params = 0
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                set_seed(args.seed + sid)
                model = fn().to(device)
                if sid == 0:
                    n_params = count_params(model)
                _, ts = train_and_eval(
                    model,
                    lambda: model(x, adj_no_loop),
                    y,
                    tr_m.to(device),
                    va_m.to(device),
                    te_m.to(device),
                    lr=hp["lr"],
                    wd=hp["wd"],
                    epochs=args.epochs,
                    is_binary=is_bin,
                )
                t_list.append(ts)
            mem = get_peak_mem_mb(device)
            print(
                f"[eff_modern] {ds:14s} | {mname:12s}: prep={prep_s:.3f}s | "
                f"train={np.mean(t_list):.3f}s | mem={mem:.1f} MB | params={n_params}"
            )
            rows.append(
                {
                    "dataset": ds,
                    "model": mname,
                    "prep_s": round(prep_s, 4),
                    "avg_train_s": round(float(np.mean(t_list)), 3),
                    "peak_mem_mb": mem,
                    "params": n_params,
                }
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="ParityGNN KBS Phase-2 Experiments")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        choices=[
            "all",
            "appnp_and_classic",
            "modern_sota",
            "adversarial_robustness",
            "low_label_stress",
            "efficiency_modern",
        ],
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running KBS Phase-2 suite on device={device}, tasks={args.tasks}")

    tasks = (
        [
            "appnp_and_classic",
            "modern_sota",
            "adversarial_robustness",
            "low_label_stress",
            "efficiency_modern",
        ]
        if "all" in args.tasks
        else args.tasks
    )
    if "appnp_and_classic" in tasks:
        run_task_appnp_and_classic(args, device)
    if "modern_sota" in tasks:
        run_task_modern_sota(args, device)
    if "adversarial_robustness" in tasks:
        run_task_adversarial(args, device)
    if "low_label_stress" in tasks:
        run_task_low_label(args, device)
    if "efficiency_modern" in tasks:
        run_task_efficiency_modern(args, device)


if __name__ == "__main__":
    main()
