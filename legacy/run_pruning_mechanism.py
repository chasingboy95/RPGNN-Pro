"""Test the ParityGNN pruning mechanism across independent random-addition graphs.

Each Prob trajectory fixes the exact retained undirected edge count of every
round for the Random and cosine-ranked controls. The S=1 runs use the first
trajectory, selected before training. Original-only and zero-bridge retain
the full three-channel classifier and the number of scale weights.
"""

import argparse
import csv
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch_geometric.utils import to_undirected

from legacy.run_noise_robustness import inject_random_noise_edges
from legacy.run_paired_ablation import DATASETS, rwr, train_variant, zero_operator
from src.data import get_dataset, get_splits
from legacy.pruning_rwr import (
    compute_edge_cosine,
    get_warmup_features,
    prune_edges_one_step,
    strip_diagonal_and_rownorm,
)


PRUNERS = ("prob", "random", "cosine")
MODES = (*PRUNERS, "original_only", "zero_bridge", *(f"{m}_s1" for m in PRUNERS))
CONFIG_FIELDS = ("seed", "num_splits", "K", "S", "top_m", "alpha", "hidden", "dropout", "lr", "wd", "epochs")
SCHEMA_VERSION = 1


def undirected_edges(edges):
    return edges[:, edges[0] < edges[1]]


def edge_keys(edges, nodes):
    upper = undirected_edges(edges)
    return upper[0] * nodes + upper[1]


def count_added(edges, nodes, added_keys):
    if not added_keys.numel():
        return 0
    keys = edge_keys(edges, nodes)
    loc = torch.searchsorted(added_keys, keys)
    return int(((loc < added_keys.numel()) & (added_keys[loc.clamp_max(added_keys.numel() - 1)] == keys)).sum())


def build_views(edges, features, nodes, added_keys, args, random_rng):
    # Stable ordering breaks cosine ties by the undirected edge id, including
    # ties involving newly added edges. Global cosine rankings remain nested.
    upper = undirected_edges(edges)
    upper = upper[:, torch.argsort(upper[0] * nodes + upper[1])]
    order = torch.argsort(compute_edge_cosine(upper, features), descending=True, stable=True)
    ranked = upper[:, order]
    sums = {mode: [None] * args.K for mode in PRUNERS}
    first = {mode: [] for mode in PRUNERS}
    budgets = []
    noise_counts = {mode: [] for mode in PRUNERS}
    for trial in range(args.S):
        prob_edges, random_candidates = edges, upper
        budget = []
        trial_noise = {mode: [] for mode in PRUNERS}
        for depth in range(args.K):
            prob_edges = prune_edges_one_step(prob_edges, features, nodes, mode="prob")
            keep = undirected_edges(prob_edges).size(1)
            if keep > random_candidates.size(1):
                raise RuntimeError("Prob edge budgets must be nested")
            choice = torch.randperm(random_candidates.size(1), device=edges.device, generator=random_rng)
            random_candidates = random_candidates[:, choice[:keep]]
            graphs = {
                "prob": prob_edges,
                "random": to_undirected(random_candidates, num_nodes=nodes),
                "cosine": to_undirected(ranked[:, :keep], num_nodes=nodes),
            }
            budget.append(keep)
            for mode, graph in graphs.items():
                if graph.size(1) != 2 * keep:
                    raise RuntimeError(f"{mode} did not match the undirected edge budget")
                trial_noise[mode].append(count_added(graph, nodes, added_keys))
                operator = rwr(graph, nodes, args)
                previous = sums[mode][depth]
                sums[mode][depth] = operator if previous is None else (previous + operator).coalesce()
                if trial == 0:
                    first[mode].append(strip_diagonal_and_rownorm(operator))
        budgets.append(budget)
        for mode in PRUNERS:
            noise_counts[mode].append(trial_noise[mode])
    average = {
        mode: [strip_diagonal_and_rownorm(op / args.S) for op in ops]
        for mode, ops in sums.items()
    }
    return average, first, budgets, noise_counts


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--noise_ratios", type=float, nargs="+", default=[0.0, 0.4])
    p.add_argument("--noise_seeds", type=int, nargs="+", default=[442, 1442, 2442],
                   help="Independent added-edge seeds. The clean graph is run once.")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--S", type=int, default=5)
    p.add_argument("--top_m", type=int, default=32)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--num_splits", type=int, default=10)
    p.add_argument("--split_indices", type=int, nargs="+", help="Zero-based split indices")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_csv", type=Path, default=Path("results/pruning-mechanism.csv"))
    p.add_argument("--resume", action="store_true", help="Continue an existing CSV, skipping completed splits")
    args = p.parse_args()
    if args.save_csv.suffix.lower() != ".csv":
        p.error("--save_csv must end in .csv")
    if min(args.K, args.top_m, args.hidden, args.epochs, args.num_splits) < 1 or args.S < 2:
        p.error("K, top_m, hidden, epochs and num_splits must be positive, and S must be at least 2")
    if not 0 < args.alpha <= 1 or not 0 <= args.dropout < 1 or not args.lr > 0 or not args.wd >= 0:
        p.error("Invalid learning or propagation hyperparameters")
    if any(not 0 <= r <= 1 for r in args.noise_ratios):
        p.error("Noise ratios must be in [0, 1]")
    if any(not 0 <= seed < 2**63 - 100_000 for seed in (*args.noise_seeds, args.seed)):
        p.error("Seeds must be nonnegative signed 64-bit values with room for split offsets")
    args.split_indices = list(range(args.num_splits)) if args.split_indices is None else args.split_indices
    if len(set(args.split_indices)) != len(args.split_indices) or any(
        not 0 <= i < args.num_splits for i in args.split_indices
    ):
        p.error("Split indices must be distinct and in [0, num_splits)")
    return args


def graph_conditions(args):
    for ratio in dict.fromkeys(args.noise_ratios):
        for seed in ([None] if ratio == 0 else dict.fromkeys(args.noise_seeds)):
            yield ratio, seed


def row_key(row):
    seed = row["noise_seed"]
    return row["dataset"], float(row["noise_ratio"]), None if seed is None or seed == "" else int(seed), int(row["split"])


def run_dataset(dataset, args, device, config, done):
    data, _, classes = get_dataset(dataset)
    splits = get_splits(data, num_splits=args.num_splits, seed=args.seed)
    x, y = data.x.to(device), data.y.to(device)
    original_edges = data.edge_index
    clean_count = undirected_edges(original_edges).size(1)
    capacity = data.num_nodes * (data.num_nodes - 1) // 2 - clean_count
    for ratio, noise_seed in graph_conditions(args):
        pending = [i for i in args.split_indices if (dataset, ratio, noise_seed, i) not in done]
        if not pending:
            continue
        if round(clean_count * ratio) > capacity:
            raise ValueError("Requested more new undirected edges than the graph can hold")
        edges = inject_random_noise_edges(original_edges, data.num_nodes, ratio, noise_seed or 0).to(device)
        added_keys = edge_keys(edges[:, original_edges.size(1):], data.num_nodes).sort().values
        if added_keys.numel() != round(clean_count * ratio):
            raise RuntimeError("Injected edge count does not match the requested noise ratio")
        start = time.perf_counter()
        original = strip_diagonal_and_rownorm(rwr(edges, data.num_nodes, args))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        original_seconds = time.perf_counter() - start
        zero = zero_operator(original)
        for split in pending:
            print(f"{dataset} noise={ratio:.0%} graph_seed={noise_seed} split={split + 1} building views", flush=True)
            seed = args.seed + split
            torch.manual_seed(seed)
            masks = tuple(mask.to(device) for mask in splits[split])
            start = time.perf_counter()
            features = get_warmup_features(x, y, masks[0], device=str(device))
            rng = torch.Generator(device=device).manual_seed(seed + 10000)
            average, first, budgets, noise_counts = build_views(edges, features, data.num_nodes, added_keys, args, rng)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            row = {
                "dataset": dataset, "noise_ratio": ratio, "noise_seed": noise_seed, "split": split,
                "model_seed": seed, "config": config, "clean_edge_count": clean_count,
                "added_edge_count": added_keys.numel(), "edge_budgets": json.dumps(budgets, separators=(",", ":")),
                **{f"{m}_added_kept": json.dumps(noise_counts[m], separators=(",", ":")) for m in PRUNERS},
                "original_preproc_s": original_seconds, "paired_preproc_s": time.perf_counter() - start,
            }
            variants = {
                **{m: [original, *average[m]] for m in PRUNERS},
                "original_only": [original, *([zero] * args.K)],
                "zero_bridge": [zero, *average["prob"]],
                **{f"{m}_s1": [original, *first[m]] for m in PRUNERS},
            }
            for mode in MODES:
                row[mode], row[f"{mode}_train_s"] = train_variant(x, y, masks, classes, variants[mode], args, seed)
            yield row


def write_summary(rows, path, expected_splits):
    groups = defaultdict(list)
    for row in rows:
        groups[row_key(row)[:3]].append(row)
    sections = ["# ParityGNN pruning mechanism", "",
                f"Test accuracy in percent. Paired deltas in percentage points. Expected {expected_splits} splits per graph.",
                "S=1 uses the first trajectory. Original-only zeros the pruned channel.", "",
                "| Dataset | Added edges | Graph seed | Splits | " + " | ".join(MODES) + " |",
                "| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in MODES) + " |"]
    differences = (
        ("prob", "random"), ("cosine", "random"), ("prob", "cosine"),
        ("prob", "original_only"), ("prob", "zero_bridge"), ("prob", "prob_s1"),
        ("random", "random_s1"), ("cosine", "cosine_s1"),
    )
    contrasts = [
        "| Dataset | Added edges | Graph seed | Splits | " +
        " | ".join(f"{a} − {b}" for a, b in differences) + " |",
        "| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in differences) + " |",
    ]
    for (dataset, ratio, seed), sample in sorted(groups.items()):
        label = f"| {dataset} | {ratio:.0%} | {seed if seed is not None else '—'} | {len(sample)}/{expected_splits} | "
        values = {m: [float(r[m]) for r in sample] for m in MODES}
        sections.append(label + " | ".join(
            f"{statistics.mean(v):.2f} ± {statistics.pstdev(v):.2f}" for v in values.values()
        ) + " |")
        cells = []
        for a, b in differences:
            diffs = [x - y for x, y in zip(values[a], values[b], strict=True)]
            wins = sum(d > 0 for d in diffs)
            ties = sum(d == 0 for d in diffs)
            cells.append(f"{statistics.mean(diffs):+.2f} ({wins}/{ties}/{len(diffs) - wins - ties})")
        contrasts.append(label + " | ".join(cells) + " |")
    sections += ["", "Paired contrasts show mean difference and wins/ties/losses.", "", *contrasts, ""]
    path.write_text("\n".join(sections), encoding="utf-8")


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else torch.device("cuda:0"))
    config = json.dumps({
        "schema": SCHEMA_VERSION, "torch": str(torch.__version__), "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        **{name: getattr(args, name) for name in CONFIG_FIELDS},
    }, sort_keys=True, separators=(",", ":"))
    args.save_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    done = set()
    existing = args.save_csv.exists()
    header = None
    if existing and args.resume:
        with args.save_csv.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            header = reader.fieldnames
            for row in reader:
                if row.get("config") != config:
                    raise SystemExit("CSV configuration differs. Use the original settings or a new --save_csv.")
                if None in row or any(not math.isfinite(float(row.get(m) or "nan")) for m in MODES):
                    raise SystemExit("CSV contains an incomplete row. Remove that row before resuming.")
                key = row_key(row)
                if key in done:
                    raise SystemExit(f"CSV contains a duplicate split: {key}")
                rows.append(row)
                done.add(key)
    mode = "a" if existing and args.resume else "x"
    with args.save_csv.open(mode, newline="", encoding="utf-8") as stream:
        writer = None
        for dataset in dict.fromkeys(args.datasets):
            for row in run_dataset(dataset, args, device, config, done):
                if writer is None:
                    if header is not None and header != list(row):
                        raise SystemExit("CSV header differs from the experiment schema.")
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    if header is None:
                        writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                done.add(row_key(row))
                print("  " + " | ".join(f"{m}={row[m]:.2f}" for m in MODES), flush=True)
    summary = args.save_csv.with_suffix(".md")
    write_summary(rows, summary, args.num_splits)
    print(f"Wrote {len(rows)} paired rows to {args.save_csv} and summary to {summary}", flush=True)


if __name__ == "__main__":
    main()
