"""Shared training, evaluation, seeding, and device profiling utilities."""

import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def sync_device(device) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def reset_mem_stats(device) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_mem_mb(device) -> float:
    if not str(device).startswith("cuda"):
        return 0.0
    sync_device(device)
    return round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.inference_mode()
def eval_metric(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_binary: bool = False
) -> float:
    """Return Accuracy (multiclass) or ROC-AUC (binary) in [0, 1]."""
    scores, labels = logits[mask], y[mask]
    if is_binary:
        probs = scores.softmax(dim=-1)[:, 1].cpu().numpy()
        return float(roc_auc_score(labels.cpu().numpy(), probs))
    return float((scores.argmax(dim=-1) == labels).float().mean().item())


def train_and_eval(
    model: nn.Module,
    forward_fn,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    lr: float,
    wd: float = 5e-4,
    epochs: int = 300,
    is_binary: bool = False,
):
    """Standard full-batch training loop selecting best checkpoint by (val_metric, -val_loss).

    Returns:
        (test_score_pct, train_time_s)
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_val_score = -1.0
    best_val_loss = float("inf")
    best_logits = None

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = forward_fn()
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            logits = forward_fn()
            val_loss = F.cross_entropy(logits[val_mask], y[val_mask]).item()
            val_score = eval_metric(logits, y, val_mask, is_binary=is_binary)
            if (val_score, -val_loss) > (best_val_score, -best_val_loss):
                best_val_score = val_score
                best_val_loss = val_loss
                best_logits = logits

    train_s = time.perf_counter() - t0
    test_pct = eval_metric(best_logits, y, test_mask, is_binary=is_binary) * 100.0
    return test_pct, train_s
