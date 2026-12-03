import os

import torch
from torch_geometric.datasets import Actor, HeterophilousGraphDataset, Planetoid, WebKB
from torch_geometric.utils import remove_self_loops, to_undirected


def get_dataset(name: str, root: str = "./data"):
    name_lower = name.lower()
    if name_lower in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(
            root=os.path.join(root, "Planetoid"), name=name_lower.capitalize()
        )
    elif name_lower in ["texas", "cornell", "wisconsin"]:
        dataset = WebKB(root=os.path.join(root, "WebKB"), name=name_lower.capitalize())
    elif name_lower == "actor":
        dataset = Actor(root=os.path.join(root, "Actor"))
    elif name_lower in ["roman-empire", "amazon-ratings", "minesweeper", "tolokers"]:
        dataset = HeterophilousGraphDataset(
            root=os.path.join(root, "Hetero"), name=name_lower
        )
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    data = dataset[0]
    # 统一转为无向图并去除原始自环（后续剪枝/RWR阶段显式控制自环）
    edge_index, _ = remove_self_loops(data.edge_index)
    data.edge_index = to_undirected(edge_index, num_nodes=data.num_nodes)
    return data, dataset.num_features, dataset.num_classes


def generate_splits(
    y: torch.Tensor, num_splits: int = 10, train_ratio=0.48, val_ratio=0.32, seed=42
):
    """生成标准的 48% / 32% / 20% 类别分层随机划分，保证所有方法与消融严格对齐。"""
    num_nodes = y.size(0)
    num_classes = int(y.max().item()) + 1
    splits = []
    g = torch.Generator().manual_seed(seed)

    for _ in range(num_splits):
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)

        for c in range(num_classes):
            idx = (y == c).nonzero(as_tuple=False).view(-1)
            perm = idx[torch.randperm(idx.size(0), generator=g)]
            n_train = max(1, int(len(perm) * train_ratio))
            n_val = max(1, int(len(perm) * val_ratio))
            train_mask[perm[:n_train]] = True
            val_mask[perm[n_train : n_train + n_val]] = True
            test_mask[perm[n_train + n_val :]] = True

        splits.append((train_mask, val_mask, test_mask))
    return splits


def get_splits(data, num_splits: int = 10, seed: int = 42):
    """WebKB / Actor / HeterophilousGraphDataset 使用官方 10-Split；Planetoid 生成 48/32/20 划分。"""
    if (
        hasattr(data, "train_mask")
        and data.train_mask.dim() == 2
        and data.train_mask.size(1) >= num_splits
    ):
        return [
            (data.train_mask[:, i], data.val_mask[:, i], data.test_mask[:, i])
            for i in range(num_splits)
        ]
    return generate_splits(data.y, num_splits=num_splits, seed=seed)
