"""KBS v5 Final Targeted Fixes & R3 Supplementary Experiments (~10 min on RTX 2080 Ti)."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import coalesce

from experiments.run_kbs_phase2 import (
    JacobiConv,
    OrderedGNN,
    inject_dice_attack,
    inject_surrogate_grad_edge_attack,
)
from experiments.run_kbs_r3_supplement import (
    _project_l1_box,
    _undirected_unique_pairs,
    inject_prbcd_pgd_topology_attack,
)
from experiments.run_kbs_revision import SAGEResLN, build_weighted_parity_rwr
from src.baselines import FAGCN, GAT, GCN, GPRGNN, MLP, H2GCNLite
from src.config import ALL_DATASETS, get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import (
    count_params,
    eval_metric,
    get_peak_mem_mb,
    reset_mem_stats,
    set_seed,
    train_and_eval,
)
from src.graph_ops import build_sym_norm_adj, inject_random_noise_edges
from src.model import ParityGNN
from src.operators import (
    compute_edge_cosine,
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


# ---------------------------------------------------------------------------
# Task 1: Isolated Subprocess Table 6 GPU Memory Re-Profiling
# ---------------------------------------------------------------------------
def _profile_single_variant(ds: str, variant: str, device: str) -> dict:
    hp = get_hparams(ds)
    is_bin = is_binary_dataset(ds)
    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=10, seed=42)
    tr_m, va_m, te_m = splits[0]
    x, y = data.x.to(device), data.y.to(device)
    tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

    set_seed(42)
    if variant == "ParityGNN (Cold-Start)":
        reset_mem_stats(device)
        t0 = time.perf_counter()
        odd_raw, even_raw, _ = compute_parity_rwr_topm(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
        )
        h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
        pur_op = compute_soft_purified_rwr_topm(
            data.edge_index, h_warm, data.num_nodes, alpha=hp["alpha"],
            temp=hp["temp"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
        )
        ops = [odd_raw, even_raw, pur_op]
        m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]).to(device)
        _, _ = train_and_eval(
            m, lambda: m(x, ops), y, tr_d, va_d, te_d,
            lr=hp["lr"], wd=hp["wd"], epochs=300, is_binary=is_bin
        )
        total_t = time.perf_counter() - t0
        mem = get_peak_mem_mb(device)
        return {"dataset": ds, "model": variant, "params": count_params(m), "time_s": round(total_t, 4), "peak_mem_mb": round(mem, 2)}

    odd_raw, even_raw, _ = compute_parity_rwr_topm(
        data.edge_index, data.num_nodes, alpha=hp["alpha"],
        num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
    )
    h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
    if variant == "ParityGNN (Cached)":
        pur_op = compute_soft_purified_rwr_topm(
            data.edge_index, h_warm, data.num_nodes, alpha=hp["alpha"],
            temp=hp["temp"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
        )
        ops = [odd_raw, even_raw, pur_op]
    else:
        cos_sim = compute_edge_cosine(data.edge_index.to(device), h_warm)
        soft_w = torch.sigmoid((cos_sim - cos_sim.mean()) / hp["temp"]).clamp(min=1e-4)
        sp_odd, sp_even = build_weighted_parity_rwr(
            data.edge_index, data.num_nodes, edge_weight=soft_w, alpha=hp["alpha"],
            num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
        )
        if variant == "Soft-Parity Only (Cached)":
            ops = [sp_odd, sp_even]
        elif variant == "Soft-Parity + Raw (Cached)":
            ops = [odd_raw, even_raw, sp_odd, sp_even]
        else:
            raise ValueError(variant)

    del h_warm
    reset_mem_stats(device)
    set_seed(42)
    m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=len(ops), dropout=hp["dropout"]).to(device)
    _, dt = train_and_eval(
        m, lambda: m(x, ops), y, tr_d, va_d, te_d,
        lr=hp["lr"], wd=hp["wd"], epochs=300, is_binary=is_bin
    )
    mem = get_peak_mem_mb(device)
    return {"dataset": ds, "model": variant, "params": count_params(m), "time_s": round(dt, 4), "peak_mem_mb": round(mem, 2)}


def run_task_table6_reprofile(args, device: str):
    out_csv = "results/v5_fix_table6_mem.csv"
    os.makedirs("results", exist_ok=True)
    datasets = ["roman-empire", "amazon-ratings", "tolokers"]
    variants = [
        "ParityGNN (Cached)",
        "Soft-Parity Only (Cached)",
        "Soft-Parity + Raw (Cached)",
        "ParityGNN (Cold-Start)",
    ]
    rows = []
    for ds in datasets:
        for var in variants:
            cmd = [
                sys.executable, "-m", "experiments.run_kbs_v5_fixes",
                "--internal_single_profile", ds, var, "--device", device,
            ]
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            res = json.loads(out)
            rows.append(res)
            print(f"[table6_iso] {ds:14s} | {var:26s} | params={res['params']} | {res['time_s']:.2f}s | {res['peak_mem_mb']:.1f}MB")

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 2: Adaptive Parity-Aware Surrogate PR-BCD + Top-3 Clean SOTA Controls
# ---------------------------------------------------------------------------
class _AdaptiveParitySurrogate(nn.Module):
    """Differentiable 2-hop parity-decoupled surrogate (ego || P_1hop || P_2hop) + LayerNorm."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(3)])
        self.cls = nn.Linear(hidden_dim * 3, out_dim)
        self.dropout = dropout

    def _row_prop(self, ei: torch.Tensor, ew: torch.Tensor, h: torch.Tensor, num_nodes: int) -> torch.Tensor:
        row, col = ei[0], ei[1]
        deg = torch.zeros(num_nodes, device=h.device, dtype=ew.dtype)
        deg.index_add_(0, row, ew)
        w_norm = ew / deg[row].clamp(min=1e-6)
        out = torch.zeros_like(h)
        out.index_add_(0, row, h[col] * w_norm.unsqueeze(-1))
        return out

    def forward(self, x: torch.Tensor, ei: torch.Tensor, ew: torch.Tensor, num_nodes: int) -> torch.Tensor:
        h_ego = F.relu(self.proj(F.dropout(x, p=self.dropout, training=self.training)))
        h1 = self._row_prop(ei, ew, h_ego, num_nodes)
        h2 = self._row_prop(ei, ew, h1, num_nodes)
        z = torch.cat([self.norms[0](h_ego), self.norms[1](h1), self.norms[2](h2)], dim=-1)
        return self.cls(F.dropout(z, p=self.dropout, training=self.training))


def inject_adaptive_parity_prbcd(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    num_nodes: int,
    budget_ratio: float,
    seed: int = 42,
    device: str = "cuda",
    block_size: int = 40000,
    pgd_steps: int = 20,
    lr_pgd: float = 0.2,
) -> torch.Tensor:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    pairs = _undirected_unique_pairs(edge_index, num_nodes)
    num_undir = pairs.size(1)
    budget = max(1, int(round(budget_ratio * num_undir)))

    u_ex = pairs[0].numpy().astype(np.int64)
    v_ex = pairs[1].numpy().astype(np.int64)
    exist_codes = set((u_ex * num_nodes + v_ex).tolist())

    x_d, y_d, tr_d = x.to(device), y.to(device), train_mask.to(device)
    num_classes = int(y.max().item()) + 1
    clean_ei = torch.cat([pairs.to(device), pairs.flip(0).to(device)], dim=1)
    clean_w = torch.ones(clean_ei.size(1), device=device)

    surr = _AdaptiveParitySurrogate(x.size(1), 64, num_classes, dropout=0.3).to(device)
    opt = torch.optim.Adam(surr.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(150):
        surr.train()
        opt.zero_grad(set_to_none=True)
        logits = surr(x_d, clean_ei, clean_w, num_nodes)
        loss = F.cross_entropy(logits[tr_d], y_d[tr_d])
        loss.backward()
        opt.step()

    surr.eval()
    for p in surr.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pseudo_y = surr(x_d, clean_ei, clean_w, num_nodes).argmax(dim=-1)
    target_y = torch.where(tr_d, y_d, pseudo_y)

    n_ex_cand = min(num_undir, block_size // 2)
    ex_idx = rng.choice(num_undir, size=n_ex_cand, replace=False) if n_ex_cand < num_undir else np.arange(num_undir)
    ex_cand_u, ex_cand_v = u_ex[ex_idx], v_ex[ex_idx]
    ex_mask = np.zeros(num_undir, dtype=bool)
    ex_mask[ex_idx] = True
    fixed_u, fixed_v = u_ex[~ex_mask], v_ex[~ex_mask]

    n_add_cand = max(budget * 4, block_size - n_ex_cand)
    add_u_l, add_v_l, added_codes = [], [], set()
    batch = max(n_add_cand * 2, 4096)
    while len(add_u_l) < n_add_cand:
        cu = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        cv = rng.integers(0, num_nodes, size=batch, dtype=np.int64)
        ok = cu != cv
        lo, hi = np.minimum(cu[ok], cv[ok]), np.maximum(cu[ok], cv[ok])
        for a, b, c in zip(lo.tolist(), hi.tolist(), (lo * num_nodes + hi).tolist()):
            if c not in exist_codes and c not in added_codes:
                added_codes.add(c)
                add_u_l.append(a)
                add_v_l.append(b)
                if len(add_u_l) == n_add_cand:
                    break

    cand_u = np.concatenate([ex_cand_u, np.array(add_u_l, dtype=np.int64)])
    cand_v = np.concatenate([ex_cand_v, np.array(add_v_l, dtype=np.int64)])
    base_state = np.concatenate([np.ones(n_ex_cand, dtype=np.float32), np.zeros(n_add_cand, dtype=np.float32)])

    cand_ei = torch.cat([
        torch.stack([torch.tensor(cand_u, device=device), torch.tensor(cand_v, device=device)], dim=0),
        torch.stack([torch.tensor(cand_v, device=device), torch.tensor(cand_u, device=device)], dim=0),
    ], dim=1)
    base_t = torch.tensor(base_state, dtype=torch.float32, device=device)

    if len(fixed_u) > 0:
        fixed_ei = torch.cat([
            torch.stack([torch.tensor(fixed_u, device=device), torch.tensor(fixed_v, device=device)], dim=0),
            torch.stack([torch.tensor(fixed_v, device=device), torch.tensor(fixed_u, device=device)], dim=0),
        ], dim=1)
        fixed_w = torch.ones(fixed_ei.size(1), device=device)
        full_ei = torch.cat([fixed_ei, cand_ei], dim=1)
    else:
        fixed_w = torch.empty(0, device=device)
        full_ei = cand_ei

    p_flip = torch.zeros(len(cand_u), device=device, requires_grad=True)
    for step in range(pgd_steps):
        if p_flip.grad is not None:
            p_flip.grad.zero_()
        eff_w = base_t * (1.0 - p_flip) + (1.0 - base_t) * p_flip
        full_w = torch.cat([fixed_w, eff_w, eff_w], dim=0)
        logits = surr(x_d, full_ei, full_w, num_nodes)
        loss = F.cross_entropy(logits[~tr_d], target_y[~tr_d])
        grad = torch.autograd.grad(loss, p_flip)[0]
        with torch.no_grad():
            p_next = _project_l1_box(p_flip + (lr_pgd / np.sqrt(step + 1.0)) * grad, float(budget))
            p_flip.copy_(p_next)

    with torch.no_grad():
        top_idx = torch.topk(p_flip, k=min(budget, p_flip.numel())).indices.cpu().numpy()
    final_state = base_state.copy()
    final_state[top_idx] = 1.0 - final_state[top_idx]
    kept = final_state > 0.5
    fu = torch.tensor(np.concatenate([fixed_u, cand_u[kept]]), dtype=torch.long)
    fv = torch.tensor(np.concatenate([fixed_v, cand_v[kept]]), dtype=torch.long)
    return coalesce(torch.cat([torch.stack([fu, fv], dim=0), torch.stack([fv, fu], dim=0)], dim=1), num_nodes=num_nodes)


def run_task_adaptive_prbcd(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    out_csv = "results/v5_fix_adaptive_prbcd.csv"
    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x_d, y_d = data.x.to(device), data.y.to(device)

        for attack_kind in ["prbcd_gcn", "prbcd_adaptive_parity"]:
            for budget in [0.05, 0.10]:
                agg: Dict[str, List[float]] = {}
                for sid, (tr_m, va_m, te_m) in enumerate(splits):
                    if attack_kind == "prbcd_gcn":
                        ei_adv = inject_prbcd_pgd_topology_attack(
                            data.x, data.edge_index, data.y, tr_m, data.num_nodes,
                            budget_ratio=budget, seed=args.seed + sid, device=device
                        )
                    else:
                        ei_adv = inject_adaptive_parity_prbcd(
                            data.x, data.edge_index, data.y, tr_m, data.num_nodes,
                            budget_ratio=budget, seed=args.seed + sid, device=device
                        )

                    tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)
                    adj_no_loop = build_sym_norm_adj(ei_adv, data.num_nodes, add_loops=False, device=device)

                    for mname, builder, use_ei in [
                        ("GraphSAGE+Res+LN", lambda: SAGEResLN(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), True),
                        ("OrderedGNN", lambda: OrderedGNN(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), False),
                        ("JacobiConv", lambda: JacobiConv(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), False),
                        ("H2GCN-Lite", lambda: H2GCNLite(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), False),
                    ]:
                        set_seed(args.seed + sid)
                        m = builder().to(device)
                        arg = ei_adv.to(device) if use_ei else adj_no_loop
                        sc, _ = train_and_eval(
                            m, lambda m=m, arg=arg: m(x_d, arg), y_d, tr_d, va_d, te_d,
                            lr=hp["lr"], wd=hp["wd"], epochs=args.epochs, is_binary=is_bin
                        )
                        agg.setdefault(mname, []).append(sc)

                    if attack_kind == "prbcd_adaptive_parity":
                        odd_raw, even_raw, _ = compute_parity_rwr_topm(
                            ei_adv, data.num_nodes, alpha=hp["alpha"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
                        )
                        set_seed(args.seed + sid)
                        h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
                        cos_sim = compute_edge_cosine(ei_adv.to(device), h_warm)
                        soft_w = torch.sigmoid((cos_sim - cos_sim.mean()) / hp["temp"]).clamp(min=1e-4)
                        pur_op = compute_soft_purified_rwr_topm(
                            ei_adv, h_warm, data.num_nodes, alpha=hp["alpha"], temp=hp["temp"],
                            num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
                        )
                        sp_odd, sp_even = build_weighted_parity_rwr(
                            ei_adv, data.num_nodes, edge_weight=soft_w, alpha=hp["alpha"],
                            num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
                        )
                        for vname, ops in [
                            ("w/o Soft-Purified", [odd_raw, even_raw]),
                            ("ParityGNN (Full)", [odd_raw, even_raw, pur_op]),
                            ("Soft-Parity Only", [sp_odd, sp_even]),
                            ("Soft-Parity + Raw", [odd_raw, even_raw, sp_odd, sp_even]),
                        ]:
                            set_seed(args.seed + sid)
                            m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=len(ops), dropout=hp["dropout"]).to(device)
                            sc, _ = train_and_eval(
                                m, lambda m=m, ops=ops: m(x_d, ops), y_d, tr_d, va_d, te_d,
                                lr=hp["lr"], wd=hp["wd"], epochs=args.epochs, is_binary=is_bin
                            )
                            agg.setdefault(vname, []).append(sc)

                for mname, vals in agg.items():
                    print(f"[{attack_kind}] {ds:12s} | {int(budget*100):2d}% | {mname:18s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%")
                    rows.append({
                        "dataset": ds, "attack": attack_kind, "budget_ratio": budget, "model": mname,
                        "mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                        "splits": ";".join(f"{v:.4f}" for v in vals),
                    })

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 3: Validation-Tuned Hard-Warmup Pruning Control
# ---------------------------------------------------------------------------
def _prune_quantile(edge_index: torch.Tensor, h_warm: torch.Tensor, num_nodes: int, keep_q: float) -> torch.Tensor:
    pairs = _undirected_unique_pairs(edge_index, num_nodes)
    if pairs.size(1) == 0:
        return edge_index
    sim = compute_edge_cosine(pairs, h_warm.detach().cpu())
    thresh = torch.quantile(sim, 1.0 - keep_q)
    keep = sim >= thresh
    if keep.sum().item() == 0:
        keep = torch.ones_like(keep, dtype=torch.bool)
    kept = pairs[:, keep]
    return coalesce(torch.cat([kept, kept.flip(0)], dim=1), num_nodes=num_nodes)


def run_task_tuned_hard_warmup(args, device: str):
    datasets = args.datasets or ["roman-empire", "cora"]
    out_csv = "results/v5_fix_tuned_hard_pruning.csv"
    os.makedirs("results", exist_ok=True)
    rows = []
    settings = [("dice", 0.20), ("dice", 0.40), ("grad_edge", 0.20), ("grad_edge", 0.40)]
    keep_grid = [0.60, 0.70, 0.80, 0.90]

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x_d, y_d = data.x.to(device), data.y.to(device)

        for attack, budget in settings:
            vals, chosen_qs = [], []
            ei_dice = inject_dice_attack(data.edge_index, data.y, data.num_nodes, budget, seed=args.seed) if attack == "dice" else None

            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                ei_adv = ei_dice if attack == "dice" else inject_surrogate_grad_edge_attack(
                    data.x, data.edge_index, data.y, tr_m, data.num_nodes, budget, seed=args.seed + sid, device=device
                )
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)
                set_seed(args.seed + sid)
                h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)

                best_val, best_test, best_q = -1.0, 0.0, 0.8
                for q in keep_grid:
                    ei_q = _prune_quantile(ei_adv, h_warm, data.num_nodes, q)
                    odd_q, even_q, _ = compute_parity_rwr_topm(
                        ei_q, data.num_nodes, alpha=hp["alpha"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
                    )
                    set_seed(args.seed + sid)
                    m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=2, dropout=hp["dropout"]).to(device)
                    opt = torch.optim.Adam(m.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
                    b_vs, b_vl, b_logits = -1.0, float("inf"), None
                    for _ in range(args.epochs):
                        m.train()
                        opt.zero_grad(set_to_none=True)
                        out = m(x_d, [odd_q, even_q])
                        F.cross_entropy(out[tr_d], y_d[tr_d]).backward()
                        opt.step()
                        m.eval()
                        with torch.inference_mode():
                            lg = m(x_d, [odd_q, even_q])
                            vl = F.cross_entropy(lg[va_d], y_d[va_d]).item()
                            vs = eval_metric(lg, y_d, va_d, is_binary=is_bin)
                            if (vs, -vl) > (b_vs, -b_vl):
                                b_vs, b_vl, b_logits = vs, vl, lg
                    t_sc = eval_metric(b_logits, y_d, te_d, is_binary=is_bin) * 100.0
                    if b_vs > best_val:
                        best_val, best_test, best_q = b_vs, t_sc, q
                vals.append(best_test)
                chosen_qs.append(best_q)

            print(f"[tuned_hard] {ds:12s} | {attack:9s} {int(budget*100):2d}% | Hard-Warmup(Tuned): {np.mean(vals):6.2f} ± {np.std(vals):.2f}% (avg_q={np.mean(chosen_qs):.2f})")
            rows.append({
                "dataset": ds, "attack": attack, "budget_ratio": budget,
                "model": "ParityGNN + Hard-Warmup (Tuned)",
                "mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                "avg_keep_q": round(float(np.mean(chosen_qs)), 3),
                "splits": ";".join(f"{v:.4f}" for v in vals),
            })

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


# ---------------------------------------------------------------------------
# Task 4: Missing 10-Split Stds + Max Deviation Audit
# ---------------------------------------------------------------------------
def run_task_missing_stds_and_maxdev(args, device: str):
    os.makedirs("results", exist_ok=True)
    std_csv = "results/v5_fix_missing_stds.csv"
    std_rows = []
    for ds in ALL_DATASETS:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
        x_d, y_d = data.x.to(device), data.y.to(device)
        adj_loop = build_sym_norm_adj(data.edge_index, data.num_nodes, add_loops=True, device=device)
        adj_noloop = build_sym_norm_adj(data.edge_index, data.num_nodes, add_loops=False, device=device)
        ei_d = data.edge_index.to(device)

        builders = {
            "MLP": (lambda: MLP(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), None),
            "GCN": (lambda: GCN(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), adj_loop),
            "GAT": (lambda: GAT(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), ei_d),
            "FAGCN": (lambda: FAGCN(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), ei_d),
            "GPR-GNN": (lambda: GPRGNN(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"], alpha=hp["alpha"]), adj_loop),
            "H2GCN-Lite": (lambda: H2GCNLite(in_dim, hp["hidden"], out_dim, dropout=hp["dropout"]), adj_noloop),
        }
        for mname, (builder, graph_arg) in builders.items():
            vals = []
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)
                set_seed(args.seed + sid)
                m = builder().to(device)
                fn = (lambda m=m: m(x_d)) if graph_arg is None else (lambda m=m, g=graph_arg: m(x_d, g))
                sc, _ = train_and_eval(m, fn, y_d, tr_d, va_d, te_d, lr=hp["lr"], wd=hp["wd"], epochs=args.epochs, is_binary=is_bin)
                vals.append(sc)
            print(f"[std_11] {ds:14s} | {mname:10s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%")
            std_rows.append({
                "dataset": ds, "model": mname,
                "mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
            })

    with open(std_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(std_rows[0].keys()))
        w.writeheader()
        w.writerows(std_rows)
    print(f"Saved {std_csv}")

    max_csv = "results/v5_fix_maxdev.csv"
    max_rows = []
    for ds in ["cora", "roman-empire", "amazon-ratings", "minesweeper"]:
        data, _, _ = get_dataset(ds)
        tr_m = get_splits(data, num_splits=args.num_splits, seed=args.seed)[0][0]
        set_seed(args.seed)
        h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
        corruptions = [
            ("random_40", inject_random_noise_edges(data.edge_index, data.num_nodes, 0.40, seed=args.seed)),
            ("dice_40", inject_dice_attack(data.edge_index, data.y, data.num_nodes, 0.40, seed=args.seed)),
            ("margin_hub_40", inject_surrogate_grad_edge_attack(data.x, data.edge_index, data.y, tr_m, data.num_nodes, 0.40, seed=args.seed, device=device)),
            ("prbcd_10", inject_prbcd_pgd_topology_attack(data.x, data.edge_index, data.y, tr_m, data.num_nodes, 0.10, seed=args.seed, device=device)),
        ]
        for cname, ei_cor in corruptions:
            pairs = _undirected_unique_pairs(ei_cor, data.num_nodes)
            sim = compute_edge_cosine(pairs.to(device), h_warm).cpu().numpy()
            max_dev = float(np.max(np.abs(sim - sim.mean())))
            print(f"[maxdev] {ds:14s} | {cname:13s} | max|s-mu|={max_dev:.4f}")
            max_rows.append({"dataset": ds, "corruption": cname, "max_abs_dev": round(max_dev, 4)})

    with open(max_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(max_rows[0].keys()))
        w.writeheader()
        w.writerows(max_rows)
    print(f"Saved {max_csv}")


def main():
    parser = argparse.ArgumentParser(description="KBS v5 Final Targeted Fixes")
    parser.add_argument("--tasks", nargs="+", default=["all"],
                        choices=["all", "table6_mem_reprofile", "adaptive_prbcd_and_strong_baselines",
                                 "tuned_hard_warmup", "missing_stds_and_maxdev"])
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--internal_single_profile", nargs=2, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.internal_single_profile is not None:
        ds, var = args.internal_single_profile
        print(json.dumps(_profile_single_variant(ds, var, args.device)))
        return

    t0 = time.perf_counter()
    tasks = (
        ["table6_mem_reprofile", "adaptive_prbcd_and_strong_baselines", "tuned_hard_warmup", "missing_stds_and_maxdev"]
        if "all" in args.tasks else args.tasks
    )
    dispatch = {
        "table6_mem_reprofile": run_task_table6_reprofile,
        "adaptive_prbcd_and_strong_baselines": run_task_adaptive_prbcd,
        "tuned_hard_warmup": run_task_tuned_hard_warmup,
        "missing_stds_and_maxdev": run_task_missing_stds_and_maxdev,
    }
    for t in tasks:
        print(f"\n================ Running v5 fix task: {t} ================")
        dispatch[t](args, args.device)
    print(f"\nAll v5 fix tasks completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
