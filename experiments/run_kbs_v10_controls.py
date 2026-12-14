"""KBS v10 Controlled 4th-Channel Soft vs. Hard Replacement & Isolated Table 3 Timing (~2 min on RTX 2080 Ti).

Outputs:
  - results/v10_dsagnn_iso_timing.csv
  - results/v10_4th_channel_hard_vs_soft.csv
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import coalesce, remove_self_loops

from experiments.run_kbs_phase2 import (
    inject_dice_attack,
    inject_surrogate_grad_edge_attack,
)
from experiments.run_kbs_r3_supplement import _undirected_unique_pairs
from experiments.run_kbs_v5_fixes import _prune_quantile
from experiments.run_kbs_v9_dsagnn_comparison import DSAGNN
from src.config import get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import (
    count_params,
    eval_metric,
    get_peak_mem_mb,
    reset_mem_stats,
    set_seed,
    train_and_eval,
)
from src.model import ParityGNN
from src.operators import (
    compute_edge_cosine,
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


def _prune_median(edge_index: torch.Tensor, h_warm: torch.Tensor, num_nodes: int) -> torch.Tensor:
    pairs = _undirected_unique_pairs(edge_index, num_nodes)
    if pairs.size(1) == 0:
        return edge_index
    sim = compute_edge_cosine(pairs, h_warm.detach().cpu())
    keep = sim >= sim.mean()
    if keep.sum().item() == 0:
        keep = torch.ones_like(keep, dtype=torch.bool)
    kept = pairs[:, keep]
    return coalesce(torch.cat([kept, kept.flip(0)], dim=1), num_nodes=num_nodes)


def _train_eval_split(m, x_d, ops, y_d, tr_d, va_d, te_d, lr, wd, epochs, is_bin):
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    b_vs, b_vl, b_logits = -1.0, float("inf"), None
    for _ in range(epochs):
        m.train()
        opt.zero_grad(set_to_none=True)
        out = m(x_d, ops)
        F.cross_entropy(out[tr_d], y_d[tr_d]).backward()
        opt.step()
        m.eval()
        with torch.inference_mode():
            lg = m(x_d, ops)
            vl = F.cross_entropy(lg[va_d], y_d[va_d]).item()
            vs = eval_metric(lg, y_d, va_d, is_binary=is_bin)
            if (vs, -vl) > (b_vs, -b_vl):
                b_vs, b_vl, b_logits = vs, vl, lg
    t_sc = eval_metric(b_logits, y_d, te_d, is_binary=is_bin) * 100.0
    return b_vs, t_sc


def run_task_4th_channel_control(device: str, seed: int = 42, epochs: int = 300):
    out_csv = "results/v10_4th_channel_hard_vs_soft.csv"
    os.makedirs("results", exist_ok=True)
    rows = []
    datasets = ["roman-empire", "cora"]
    settings = [("dice", 0.20), ("dice", 0.40), ("grad_edge", 0.20), ("grad_edge", 0.40)]
    keep_grid = [0.60, 0.70, 0.80, 0.90]

    for ds in datasets:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=10, seed=seed)
        x_d, y_d = data.x.to(device), data.y.to(device)

        for attack, budget in settings:
            ei_dice = (
                inject_dice_attack(data.edge_index, data.y, data.num_nodes, budget, seed=seed)
                if attack == "dice"
                else None
            )
            sc_soft, sc_hard_med, sc_hard_tuned, chosen_qs = [], [], [], []

            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                ei_adv = (
                    ei_dice
                    if attack == "dice"
                    else inject_surrogate_grad_edge_attack(
                        data.x, data.edge_index, data.y, tr_m, data.num_nodes,
                        budget, seed=seed + sid, device=device,
                    )
                )
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)

                odd_raw, even_raw, _ = compute_parity_rwr_topm(
                    ei_adv, data.num_nodes, alpha=hp["alpha"],
                    num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
                )
                set_seed(seed + sid)
                h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)

                # (A) Full (4th-Soft, Ours)
                pur_soft = compute_soft_purified_rwr_topm(
                    ei_adv, h_warm, data.num_nodes, alpha=hp["alpha"],
                    temp=hp["temp"], num_iters=10, top_m=hp["top_m"],
                    zero_diag=True, device=device,
                )
                set_seed(seed + sid)
                m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]).to(device)
                _, t_soft = _train_eval_split(
                    m, x_d, [odd_raw, even_raw, pur_soft], y_d, tr_d, va_d, te_d,
                    hp["lr"], hp["wd"], epochs, is_bin,
                )
                sc_soft.append(t_soft)

                # (B) +4th-Hard-Warmup (s_uv >= mu on 4th channel only)
                ei_med = _prune_median(ei_adv, h_warm, data.num_nodes)
                _, _, all_med = compute_parity_rwr_topm(
                    ei_med, data.num_nodes, alpha=hp["alpha"],
                    num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
                )
                set_seed(seed + sid)
                m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]).to(device)
                _, t_med = _train_eval_split(
                    m, x_d, [odd_raw, even_raw, all_med], y_d, tr_d, va_d, te_d,
                    hp["lr"], hp["wd"], epochs, is_bin,
                )
                sc_hard_med.append(t_med)

                # (C) +4th-Hard-Tuned (val-tuned keep_q on 4th channel only)
                best_val, best_test, best_q = -1.0, 0.0, 0.8
                for q in keep_grid:
                    ei_q = _prune_quantile(ei_adv, h_warm, data.num_nodes, q)
                    _, _, all_q = compute_parity_rwr_topm(
                        ei_q, data.num_nodes, alpha=hp["alpha"],
                        num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
                    )
                    set_seed(seed + sid)
                    m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]).to(device)
                    vs, ts = _train_eval_split(
                        m, x_d, [odd_raw, even_raw, all_q], y_d, tr_d, va_d, te_d,
                        hp["lr"], hp["wd"], epochs, is_bin,
                    )
                    if vs > best_val:
                        best_val, best_test, best_q = vs, ts, q
                sc_hard_tuned.append(best_test)
                chosen_qs.append(best_q)

            for name, vals, avg_q in [
                ("Full (4th-Soft, Ours)", sc_soft, ""),
                ("+4th-Hard-Warmup (s>=mu)", sc_hard_med, ""),
                ("+4th-Hard-Tuned (val q)", sc_hard_tuned, round(float(np.mean(chosen_qs)), 3)),
            ]:
                rows.append({
                    "dataset": ds,
                    "attack": attack,
                    "budget_ratio": budget,
                    "model": name,
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                    "avg_keep_q": avg_q,
                    "splits": ";".join(f"{v:.4f}" for v in vals),
                })
            print(
                f"[4th-ctrl] {ds:12s} | {attack:9s} {int(budget*100):2d}% | "
                f"Soft={np.mean(sc_soft):.2f}±{np.std(sc_soft):.2f} | "
                f"4th-Hard-Med={np.mean(sc_hard_med):.2f}±{np.std(sc_hard_med):.2f} | "
                f"4th-Hard-Tuned={np.mean(sc_hard_tuned):.2f}±{np.std(sc_hard_tuned):.2f} (q={np.mean(chosen_qs):.2f})"
            )

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


def _profile_single_dsagnn_or_pgnn(ds: str, variant: str, device: str) -> dict:
    hp = get_hparams(ds)
    is_bin = is_binary_dataset(ds)
    data, in_dim, out_dim = get_dataset(ds)
    splits = get_splits(data, num_splits=10, seed=42)
    tr_m, va_m, te_m = splits[0]
    x, y = data.x.to(device), data.y.to(device)
    tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)
    ei_clean, _ = remove_self_loops(data.edge_index)
    ei = ei_clean.to(device)

    set_seed(42)
    if variant == "ParityGNN (Cold-Start)":
        reset_mem_stats(device)
        t0 = time.perf_counter()
        odd_raw, even_raw, _ = compute_parity_rwr_topm(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
        )
        h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
        pur_op = compute_soft_purified_rwr_topm(
            data.edge_index, h_warm, data.num_nodes, alpha=hp["alpha"],
            temp=hp["temp"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
        )
        ops = [odd_raw, even_raw, pur_op]
        m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]).to(device)
        _, _ = train_and_eval(
            m, lambda: m(x, ops), y, tr_d, va_d, te_d,
            lr=hp["lr"], wd=hp["wd"], epochs=300, is_binary=is_bin,
        )
        total_t = time.perf_counter() - t0
        mem = get_peak_mem_mb(device)
        return {"dataset": ds, "model": variant, "params": count_params(m), "time_s": round(total_t, 4), "peak_mem_mb": round(mem, 2)}

    if variant == "ParityGNN (Cached)":
        odd_raw, even_raw, _ = compute_parity_rwr_topm(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
        )
        h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
        pur_op = compute_soft_purified_rwr_topm(
            data.edge_index, h_warm, data.num_nodes, alpha=hp["alpha"],
            temp=hp["temp"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
        )
        ops = [odd_raw, even_raw, pur_op]
        del h_warm
        reset_mem_stats(device)
        set_seed(42)
        m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=3, dropout=hp["dropout"]).to(device)
        _, dt = train_and_eval(
            m, lambda: m(x, ops), y, tr_d, va_d, te_d,
            lr=hp["lr"], wd=hp["wd"], epochs=300, is_binary=is_bin,
        )
        mem = get_peak_mem_mb(device)
        return {"dataset": ds, "model": variant, "params": count_params(m), "time_s": round(dt, 4), "peak_mem_mb": round(mem, 2)}

    if variant == "DSA-GNN (Matched K=10)":
        reset_mem_stats(device)
        m = DSAGNN(
            in_dim, out_dim, Ko=10, Ke=10,
            dropout1=hp["dropout"], dropout2=hp["dropout"],
            hidden=hp["hidden"], Gamma=hp["alpha"], Epsilon=hp["alpha"],
        ).to(device)
        _, dt = train_and_eval(
            m, lambda: m(x, ei), y, tr_d, va_d, te_d,
            lr=hp["lr"], wd=hp["wd"], epochs=300, is_binary=is_bin,
        )
        mem = get_peak_mem_mb(device)
        return {"dataset": ds, "model": variant, "params": count_params(m), "time_s": round(dt, 4), "peak_mem_mb": round(mem, 2)}

    if variant == "DSA-GNN (Val-Tuned)":
        reset_mem_stats(device)
        m = DSAGNN(
            in_dim, out_dim, Ko=11, Ke=15,
            dropout1=0.3, dropout2=0.3,
            hidden=hp["hidden"], Gamma=0.6, Epsilon=0.1,
        ).to(device)
        _, dt = train_and_eval(
            m, lambda: m(x, ei), y, tr_d, va_d, te_d,
            lr=0.01, wd=hp["wd"], epochs=300, is_binary=is_bin,
        )
        mem = get_peak_mem_mb(device)
        return {"dataset": ds, "model": variant, "params": count_params(m), "time_s": round(dt, 4), "peak_mem_mb": round(mem, 2)}

    raise ValueError(variant)


def run_task_dsagnn_iso_timing(device: str):
    out_csv = "results/v10_dsagnn_iso_timing.csv"
    os.makedirs("results", exist_ok=True)
    datasets = ["roman-empire", "minesweeper"]
    variants = [
        "ParityGNN (Cached)",
        "ParityGNN (Cold-Start)",
        "DSA-GNN (Matched K=10)",
        "DSA-GNN (Val-Tuned)",
    ]
    rows = []
    for ds in datasets:
        for var in variants:
            cmd = [
                sys.executable, "-m", "experiments.run_kbs_v10_controls",
                "--internal_profile", ds, var, "--device", device,
            ]
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            res = json.loads(out)
            rows.append(res)
            print(f"[iso_t3] {ds:12s} | {var:24s} | params={res['params']:6d} | {res['time_s']:6.2f}s | {res['peak_mem_mb']:6.1f} MB")

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--internal_profile", nargs=2, default=None)
    args = p.parse_args()

    if args.internal_profile is not None:
        ds, var = args.internal_profile
        print(json.dumps(_profile_single_dsagnn_or_pgnn(ds, var, args.device)))
        sys.exit(0)

    run_task_dsagnn_iso_timing(args.device)
    run_task_4th_channel_control(args.device)
