"""Single canonical implementation of all GNN baselines used across experiments."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import FAConv, GATConv, GCNConv


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, *_args) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.fc1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.fc2(h)


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim, cached=True)
        self.conv2 = GCNConv(hidden_dim, out_dim, cached=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GAT(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        heads: int = 8,
    ):
        super().__init__()
        head_dim = max(1, hidden_dim // heads)
        self.conv1 = GATConv(in_dim, head_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(head_dim * heads, out_dim, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class FAGCN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        eps: float = 0.3,
        num_layers: int = 2,
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            FAConv(hidden_dim, eps=eps, dropout=dropout, cached=True)
            for _ in range(num_layers)
        )
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h0 = F.relu(self.lin1(x))
        h = h0
        for conv in self.convs:
            h = conv(h, h0, edge_index)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GPRGNN(nn.Module):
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
        self.dropout = dropout
        gamma = alpha * (1.0 - alpha) ** np.arange(K + 1)
        gamma[-1] = (1.0 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(gamma, dtype=torch.float32))

    def forward(self, x: torch.Tensor, adj_loop: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        out = self.gamma[0] * h
        for weight in self.gamma[1:]:
            h = torch.sparse.mm(adj_loop, h)
            out = out + weight * h
        return out


class H2GCNLite(nn.Module):
    """Self-loop-free ego + 1-hop + 2-hop decoupled concatenation."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.emb = nn.Linear(in_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim * 3, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_no_loop: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h0 = F.relu(self.emb(x))
        h1 = torch.sparse.mm(adj_no_loop, h0)
        h2 = torch.sparse.mm(adj_no_loop, h1)
        z = F.dropout(torch.cat((h0, h1, h2), dim=-1), p=self.dropout, training=self.training)
        return self.classifier(z)


@torch.no_grad()
def precompute_fsgnn_views(
    x: torch.Tensor,
    adj_no_loop: torch.Tensor,
    adj_loop: torch.Tensor,
    num_hops: int = 3,
) -> list:
    """Precompute 1 + 2 * num_hops views: ego + hops without loops + hops with loops."""
    views = [x]
    h_no = x
    for _ in range(num_hops):
        h_no = torch.sparse.mm(adj_no_loop, h_no)
        views.append(h_no)
    h_loop = x
    for _ in range(num_hops):
        h_loop = torch.sparse.mm(adj_loop, h_loop)
        views.append(h_loop)
    return views


class FSGNN(nn.Module):
    """Feature Selection GNN (Maurya et al., 2022)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_views: int = 7,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.dropout = dropout
        self.num_views = num_views
        self.projs = nn.ModuleList(
            [nn.Linear(in_dim, hidden_dim) for _ in range(num_views)]
        )
        self.att = nn.Parameter(torch.ones(num_views))
        self.classifier = nn.Linear(hidden_dim * num_views, out_dim)

    def forward(self, views: list) -> torch.Tensor:
        weights = F.softmax(self.att, dim=0)
        reps = []
        for i, (v, proj) in enumerate(zip(views, self.projs)):
            h = F.dropout(v, p=self.dropout, training=self.training)
            h = F.relu(proj(h))
            h = F.normalize(h, p=2, dim=-1, eps=1e-8)
            reps.append(weights[i] * h)
        z = F.dropout(torch.cat(reps, dim=-1), p=self.dropout, training=self.training)
        return self.classifier(z)


class ACMGraphConv(nn.Module):
    """Adaptive Channel Mixing layer (low-pass, high-pass, identity)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc_low = nn.Linear(in_dim, out_dim)
        self.fc_high = nn.Linear(in_dim, out_dim)
        self.fc_id = nn.Linear(in_dim, out_dim)

        self.att_low = nn.Linear(out_dim, 1)
        self.att_high = nn.Linear(out_dim, 1)
        self.att_id = nn.Linear(out_dim, 1)
        self.att_mix = nn.Linear(3, 3)

    def forward(self, x: torch.Tensor, adj_low: torch.Tensor) -> torch.Tensor:
        h_low = F.relu(torch.sparse.mm(adj_low, self.fc_low(x)))
        x_hp = self.fc_high(x)
        h_high = F.relu(x_hp - torch.sparse.mm(adj_low, x_hp))
        h_id = F.relu(self.fc_id(x))

        a_low = torch.sigmoid(self.att_low(h_low))
        a_high = torch.sigmoid(self.att_high(h_high))
        a_id = torch.sigmoid(self.att_id(h_id))
        alpha = F.softmax(
            self.att_mix(torch.cat([a_low, a_high, a_id], dim=-1)), dim=-1
        )
        return alpha[:, 0:1] * h_low + alpha[:, 1:2] * h_high + alpha[:, 2:3] * h_id


class ACMGCN(nn.Module):
    """ACM-GCN (Luan et al., NeurIPS 2022) with linear classification head."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.conv1 = ACMGraphConv(in_dim, hidden_dim)
        self.conv2 = ACMGraphConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_low: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.conv1(h, adj_low)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, adj_low)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


class GloGNN(nn.Module):
    """GloGNN (Li et al., ICML 2022) — Exact Woodbury Scalable Solver O(N d^2)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_nodes: int,
        dropout: float = 0.5,
        alpha: float = 0.5,
        beta: float = 1.0,
        gamma: float = 1.0,
        orders: int = 2,
    ):
        super().__init__()
        self.dropout = dropout
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.orders = orders

        self.fc_x = nn.Linear(in_dim, hidden_dim)
        self.W_a = nn.Parameter(torch.empty(num_nodes, hidden_dim))
        nn.init.xavier_uniform_(self.W_a)

        self.orders_weight = nn.Parameter(torch.ones(orders))
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_loop: torch.Tensor) -> torch.Tensor:
        h_x = F.relu(self.fc_x(F.dropout(x, p=self.dropout, training=self.training)))
        h_a = F.relu(torch.sparse.mm(adj_loop, self.W_a))
        h_a = F.dropout(h_a, p=self.dropout, training=self.training)
        h0 = (1.0 - self.alpha) * h_x + self.alpha * h_a

        h_norm = F.normalize(h0, p=2, dim=-1, eps=1e-8)
        d = h_norm.size(1)
        lam = self.gamma + self.beta
        eye_d = torch.eye(d, device=x.device, dtype=h_norm.dtype)
        gram = h_norm.t() @ h_norm + lam * eye_d
        M = torch.linalg.solve(gram, h_norm.t()).t()

        global_term = h_norm @ (h_norm.t() @ M)
        delta = F.softmax(self.orders_weight, dim=0)
        local_term = torch.zeros_like(M)
        curr = M
        for k in range(self.orders):
            curr = torch.sparse.mm(adj_loop, curr)
            local_term = local_term + delta[k] * curr

        h_prop = global_term + self.beta * local_term
        h_out = self.norm((1.0 - self.alpha) * h0 + self.alpha * h_prop)
        h_out = F.dropout(F.relu(h_out), p=self.dropout, training=self.training)
        return self.classifier(h_out)


class GNNGuardLayer(nn.Module):
    """GNNGuard layer with cosine-similarity edge pruning and layer-wise memory."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        p0: float = 0.1,
        use_memory: bool = True,
        dropout: float = 0.0,
        cache_static_weights: bool = False,
    ):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.p0 = p0
        self.use_memory = use_memory
        self.dropout = dropout
        self.cache_static_weights = cache_static_weights
        self.beta_logit = nn.Parameter(torch.tensor(0.0)) if use_memory else None
        self._cached_key = None
        self._cached_weights = None

    @torch.no_grad()
    def _compute_edge_weights(self, h: torch.Tensor, edge_index: torch.Tensor):
        num_nodes = h.size(0)
        row, col = edge_index[0], edge_index[1]

        h_norm = F.normalize(h, p=2, dim=-1, eps=1e-8)
        sim = (h_norm[row] * h_norm[col]).sum(dim=-1)

        mask = sim >= self.p0
        sim_pruned = sim * mask.float()

        sim_sum = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        sim_sum.index_add_(0, row, sim_pruned)

        deg_surv = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        deg_surv.index_add_(0, row, mask.float())

        nbr_scale = deg_surv[row] / (deg_surv[row] + 1.0)
        nbr_w = torch.where(
            sim_sum[row] > 1e-8,
            (sim_pruned / (sim_sum[row] + 1e-8)) * nbr_scale,
            torch.zeros_like(sim_pruned),
        )
        self_w = 1.0 / (deg_surv + 1.0)
        return nbr_w, self_w

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, prev_weights=None):
        # Compute similarity on clean activations before dropout to avoid train/eval shift.
        if self.cache_static_weights and not self.use_memory:
            key = (id(h), h._version, id(edge_index), edge_index._version, h.device)
            if self._cached_key == key and self._cached_weights is not None:
                nbr_w, self_w = self._cached_weights
            else:
                nbr_w, self_w = self._compute_edge_weights(h, edge_index)
                self._cached_key = key
                self._cached_weights = (nbr_w, self_w)
        else:
            nbr_w, self_w = self._compute_edge_weights(h, edge_index)

        if self.use_memory and prev_weights is not None:
            beta = torch.sigmoid(self.beta_logit)
            prev_nbr_w, prev_self_w = prev_weights
            nbr_w = beta * prev_nbr_w + (1.0 - beta) * nbr_w
            self_w = beta * prev_self_w + (1.0 - beta) * self_w

        h_in = (
            F.dropout(h, p=self.dropout, training=self.training)
            if self.dropout > 0.0
            else h
        )
        h_lin = self.lin(h_in)
        row, col = edge_index[0], edge_index[1]
        out = h_lin * self_w.unsqueeze(-1)
        out.index_add_(0, row, h_lin[col] * nbr_w.unsqueeze(-1))
        return out, (nbr_w.detach(), self_w.detach())


class GNNGuard(nn.Module):
    """GNNGuard (Zhang & Zitnik, NeurIPS 2020)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
        p0: float = 0.1,
    ):
        super().__init__()
        self.conv1 = GNNGuardLayer(
            in_dim,
            hidden_dim,
            p0=p0,
            use_memory=False,
            dropout=0.0,
            cache_static_weights=True,
        )
        self.conv2 = GNNGuardLayer(
            hidden_dim, out_dim, p0=p0, use_memory=True, dropout=dropout
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h, w1 = self.conv1(x, edge_index, prev_weights=None)
        h = F.relu(h)
        out, _ = self.conv2(h, edge_index, prev_weights=w1)
        return out


ALL_BASELINES = (
    "MLP",
    "GCN",
    "GAT",
    "FAGCN",
    "GPR-GNN",
    "H2GCN-Lite",
    "FSGNN",
    "ACM-GCN",
    "GloGNN",
    "GNNGuard",
)
