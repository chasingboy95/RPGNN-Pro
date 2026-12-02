import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPBaseline(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.6):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, operators=None):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.fc1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.fc2(h)


class RPGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_scales: int,
        dropout: float = 0.6,
        fusion: str = "signed_cat",
    ):
        super().__init__()
        self.num_scales = num_scales
        self.dropout = dropout
        self.fusion = fusion
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        if fusion == "signed_cat":
            self.scale_weights = nn.Parameter(
                torch.full((num_scales,), 1.0 / num_scales)
            )
            self.classifier = nn.Linear(hidden_dim * 2, out_dim)
        elif fusion == "concat":
            self.classifier = nn.Linear(hidden_dim * (num_scales + 1), out_dim)
        else:
            raise ValueError(f"Unsupported fusion: {fusion}")

    def forward(self, x: torch.Tensor, operators: list):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h_ego = F.relu(self.input_proj(x))
        scale_reps = [torch.sparse.mm(op, h_ego) for op in operators]

        if self.fusion == "signed_cat":
            h_struct = sum(
                self.scale_weights[k] * scale_reps[k] for k in range(self.num_scales)
            )
            z = torch.cat([h_ego, h_struct], dim=-1)
        else:
            z = torch.cat([h_ego, *scale_reps], dim=-1)

        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.classifier(z)
