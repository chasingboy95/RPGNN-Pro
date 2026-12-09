"""Official ParityGNN architecture: orthogonal 4-channel concatenation + channel LayerNorm."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParityGNN(nn.Module):
    """ParityGNN: ego + sparse operator channels with per-channel LayerNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_ops: int = 3,
        dropout: float = 0.5,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_layernorm = use_layernorm
        self.num_channels = 1 + num_ops

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        if use_layernorm:
            self.norms = nn.ModuleList(
                [nn.LayerNorm(hidden_dim) for _ in range(self.num_channels)]
            )
        self.classifier = nn.Linear(hidden_dim * self.num_channels, out_dim)

    def forward(self, x: torch.Tensor, operators: list) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h_ego = F.relu(self.input_proj(x))
        channels = [h_ego] + [torch.sparse.mm(op, h_ego) for op in operators]

        if self.use_layernorm:
            channels = [norm(c) for norm, c in zip(self.norms, channels)]

        z = F.dropout(
            torch.cat(channels, dim=-1), p=self.dropout, training=self.training
        )
        return self.classifier(z)


# Backwards-compatible alias
ParityGNNv2 = ParityGNN
