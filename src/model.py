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
        fusion: str = "gating",  # "gating" | "concat"
    ):
        super().__init__()
        self.num_scales = num_scales
        self.dropout = dropout
        self.fusion = fusion

        # 1. 共享输入投影：大幅压缩小图参数量，防止 Texas/Wisconsin 过拟合
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # 2. 独立 Ego 分支（自身特征变换，不混入邻居消息）
        self.ego_lin = nn.Linear(hidden_dim, hidden_dim)

        # 3. 各尺度的轻量级结构变换
        self.scale_lins = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_scales)]
        )

        if fusion == "gating":
            # 总分支数 = 1 (Ego) + num_scales (RWR scales)
            self.gate_lin = nn.Linear(hidden_dim, hidden_dim)
            self.gate_vec = nn.Linear(hidden_dim, 1, bias=False)
            self.classifier = nn.Linear(hidden_dim * 2, out_dim)
        elif fusion == "concat":
            self.classifier = nn.Linear(hidden_dim * (num_scales + 1), out_dim)
        else:
            raise ValueError(f"Unsupported fusion: {fusion}")

    def forward(self, x: torch.Tensor, operators: list):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h0 = F.relu(self.input_norm(self.input_proj(x)))
        h0 = F.dropout(h0, p=self.dropout, training=self.training)

        # 独立自身表征
        h_ego = F.relu(self.ego_lin(h0))

        # 多尺度 RWR 结构表征
        scale_reps = []
        for k, op in enumerate(operators):
            h_k = torch.sparse.mm(op, h0)
            h_k = F.relu(self.scale_lins[k](h_k))
            scale_reps.append(h_k)

        if self.fusion == "gating":
            # 对多尺度结构表征做自适应加权，再与 Ego 表征显式拼接（保留自特征纯净度）
            H_stack = torch.stack(scale_reps, dim=1)  # [N, K+1, D]
            scores = self.gate_vec(torch.tanh(self.gate_lin(H_stack)))
            weights = F.softmax(scores, dim=1)
            h_struct = (weights * H_stack).sum(dim=1)
            z = torch.cat([h_ego, h_struct], dim=-1)
        else:
            z = torch.cat([h_ego] + scale_reps, dim=-1)

        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.classifier(z)
