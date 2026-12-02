import torch
import torch.nn as nn
import torch.nn.functional as F


class RPGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_scales: int,
        dropout: float = 0.6,
        fusion: str = "gating",   # "gating" | "concat"
    ):
        super().__init__()
        self.num_scales = num_scales
        self.dropout = dropout
        self.fusion = fusion

        # 每个尺度独立的特征变换编码器
        self.encoders = nn.ModuleList([
            nn.Linear(in_dim, hidden_dim) for _ in range(num_scales)
        ])

        if fusion == "gating":
            self.gate_lin = nn.Linear(hidden_dim, hidden_dim)
            self.gate_vec = nn.Linear(hidden_dim, 1, bias=False)
            self.classifier = nn.Linear(hidden_dim, out_dim)
        elif fusion == "concat":
            self.classifier = nn.Linear(hidden_dim * num_scales, out_dim)
        else:
            raise ValueError(f"Unsupported fusion: {fusion}")

    def forward(self, x: torch.Tensor, operators: list):
        scale_reps = []
        x_drop = F.dropout(x, p=self.dropout, training=self.training)

        for k, op in enumerate(operators):
            h_k = torch.sparse.mm(op, self.encoders[k](x_drop))
            h_k = F.relu(h_k)
            h_k = F.dropout(h_k, p=self.dropout, training=self.training)
            scale_reps.append(h_k)

        if self.fusion == "gating":
            # [N, K+1, D]
            H_stack = torch.stack(scale_reps, dim=1)
            scores = self.gate_vec(torch.tanh(self.gate_lin(H_stack)))  # [N, K+1, 1]
            weights = F.softmax(scores, dim=1)
            z = (weights * H_stack).sum(dim=1)  # [N, D]
        else:
            z = torch.cat(scale_reps, dim=-1)   # [N, (K+1)*D]

        return self.classifier(z)
