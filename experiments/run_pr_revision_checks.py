"""PR revision checks:
1) Short-range T=2 (1+2-hop parity) vs T=10 on Roman-Empire & Minesweeper (10 splits).
2) +Hard-Tuned with q in [0.60, 0.70, 0.80, 0.90, 1.00] (allowing no-pruning q=1.00).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon

from src.config import get_hparams, is_binary_dataset
from src.data import get_dataset, get_splits
from src.engine import set_seed, train_and_eval
from src.model import ParityGNN
from src.operators import (
    compute_parity_rwr_topm,
    compute_soft_purified_rwr_topm,
    get_warmup_features,
)

torch.sparse.check_sparse_tensor_invariants.disable()


def _pvals(a, b):
    t_p = float(ttest_rel(a, b).pvalue)
    try:
        w_p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        w_p = 1.0
    return t_p, w_p


def run_t2_check(device: str, epochs: int = 300, seed: int = 42):
    lines = ["=== TASK 1: SHORT-RANGE T=2 vs T=10 PARITY ABLATION ==="]
    for ds in ["roman-empire", "minesweeper"]:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=10, seed=seed)
        x, y = data.x.to(device), data.y.to(device)

        odd10, even10, _ = compute_parity_rwr_topm(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
        )
        odd2, even2, _ = compute_parity_rwr_topm(
            data.edge_index, data.num_nodes, alpha=hp["alpha"],
            num_iters=2, top_m=hp["top_m"], zero_diag=True, device=device,
        )

        pur_ops = []
        for s, (tr_m, _, _) in enumerate(splits):
            set_seed(seed + s)
            h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)
            pur_op = compute_soft_purified_rwr_topm(
                data.edge_index, h_warm, data.num_nodes, alpha=hp["alpha"],
                temp=hp["temp"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device,
            )
            pur_ops.append(pur_op)

        configs = [
            ("Full (T=10)",                 lambda p: [odd10, even10, p]),
            ("Full (T=2, 1+2-Hop)",         lambda p: [odd2, even2, p]),
            ("w/o Soft-Purified (T=10)",    lambda p: [odd10, even10]),
            ("w/o Soft-Purified (T=2)",     lambda p: [odd2, even2]),
        ]
        res = {}
        for cname, op_fn in configs:
            vals = []
            for s, (tr_m, va_m, te_m) in enumerate(splits):
                ops = op_fn(pur_ops[s])
                set_seed(seed + s)
                m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=len(ops), dropout=hp["dropout"]).to(device)
                sc, _ = train_and_eval(
                    m, lambda: m(x, ops), y,
                    tr_m.to(device), va_m.to(device), te_m.to(device),
                    lr=hp["lr"], wd=hp["wd"], epochs=epochs, is_binary=is_bin,
                )
                vals.append(sc * 100.0 if sc <= 1.0 else sc)
            res[cname] = vals
            msg = f"[{ds:12s}] {cname:26s}: {np.mean(vals):6.2f} ± {np.std(vals):.2f}%"
            print(msg, flush=True)
            lines.append(msg)

        for a, b in [("Full (T=10)", "Full (T=2, 1+2-Hop)"), ("w/o Soft-Purified (T=10)", "w/o Soft-Purified (T=2)")]:
            diff = np.mean(res[a]) - np.mean(res[b])
            pt, pw = _pvals(res[a], res[b])
            msg = f"  -> Delta ({a} - {b}): {diff:+.2f} pp (p_t={pt:.4g}, p_w={pw:.4g})"
            print(msg, flush=True)
            lines.append(msg)
    return lines


def run_hard_q1_check(device: str, epochs: int = 300, seed: int = 42):
    from experiments.run_kbs_v5_fixes import (
        _prune_quantile,
        eval_metric,
        inject_dice_attack,
        inject_surrogate_grad_edge_attack,
    )
    lines = ["\n=== TASK 2: +HARD-TUNED WITH q IN [0.60, 0.70, 0.80, 0.90, 1.00] ==="]
    keep_grid = [0.60, 0.70, 0.80, 0.90, 1.00]
    settings = [("dice", 0.20), ("dice", 0.40), ("grad_edge", 0.20), ("grad_edge", 0.40)]

    for ds in ["roman-empire", "cora"]:
        hp = get_hparams(ds)
        is_bin = is_binary_dataset(ds)
        data, in_dim, out_dim = get_dataset(ds)
        splits = get_splits(data, num_splits=10, seed=seed)
        x_d, y_d = data.x.to(device), data.y.to(device)

        for attack, budget in settings:
            vals, chosen_qs = [], []
            ei_dice = inject_dice_attack(data.edge_index, data.y, data.num_nodes, budget, seed=seed) if attack == "dice" else None
            for sid, (tr_m, va_m, te_m) in enumerate(splits):
                ei_adv = ei_dice if attack == "dice" else inject_surrogate_grad_edge_attack(
                    data.x, data.edge_index, data.y, tr_m, data.num_nodes, budget, seed=seed + sid, device=device
                )
                tr_d, va_d, te_d = tr_m.to(device), va_m.to(device), te_m.to(device)
                set_seed(seed + sid)
                h_warm = get_warmup_features(data.x, data.y, tr_m, device=device)

                best_val, best_test, best_q = -1.0, 0.0, 1.0
                for q in keep_grid:
                    ei_q = ei_adv if q >= 1.0 else _prune_quantile(ei_adv, h_warm, data.num_nodes, q)
                    odd_q, even_q, _ = compute_parity_rwr_topm(
                        ei_q, data.num_nodes, alpha=hp["alpha"], num_iters=10, top_m=hp["top_m"], zero_diag=True, device=device
                    )
                    set_seed(seed + sid)
                    m = ParityGNN(in_dim, hp["hidden"], out_dim, num_ops=2, dropout=hp["dropout"]).to(device)
                    opt = torch.optim.Adam(m.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
                    b_vs, b_vl, b_logits = -1.0, float("inf"), None
                    for _ in range(epochs):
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

            n_q1 = sum(1 for q in chosen_qs if q >= 1.0)
            msg = f"[{ds:12s} | {attack:9s} {int(budget*100):2d}%] Hard-Tuned(q<=1.0): {np.mean(vals):6.2f} ± {np.std(vals):.2f}% (avg_q={np.mean(chosen_qs):.2f}, q=1.0 count={n_q1}/10)"
            print(msg, flush=True)
            lines.append(msg)
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["t2", "hard_q1"], choices=["t2", "hard_q1"])
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}", flush=True)
    os.makedirs("results", exist_ok=True)

    out_lines = [f"Device: {device}"]
    if "t2" in args.tasks:
        out_lines.extend(run_t2_check(device, epochs=args.epochs))
    if "hard_q1" in args.tasks:
        out_lines.extend(run_hard_q1_check(device, epochs=args.epochs))

    out_path = "results/pr_revision_checks.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"\nALL DONE! Results saved to {out_path}", flush=True)
