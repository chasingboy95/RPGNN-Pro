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
            self.gate_lin = nn.Linear(hidden_dim, hidden_dim)
            self.gate_vec = nn.Linear(hidden_dim, 1, bias=False)
            self.classifier = nn.Linear(
                hidden_dim, out_dim
            )  # 输出维度回到 hidden_dim，减少小图过拟合
        elif fusion == "concat":
            self.classifier = nn.Linear(hidden_dim * (num_scales + 1), out_dim)
        elif fusion == "tri_channel":
            # 通道 1: h_ego | 通道 2: 原图 RWR (k=0) | 通道 3: 剪枝尺度加权聚合 (k=1..K)
            n_pruned = max(1, num_scales - 1)
            self.scale_weights = nn.Parameter(torch.full((n_pruned,), 1.0 / n_pruned))
            self.classifier = nn.Linear(hidden_dim * 3, out_dim)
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
            # 将 h_ego 与 K+1 个 RWR 尺度统一放入门控竞争权重：[N, K+2, D]
            all_reps = [h_ego] + scale_reps
            H_stack = torch.stack(all_reps, dim=1)
            scores = self.gate_vec(torch.tanh(self.gate_lin(H_stack)))
            weights = F.softmax(scores, dim=1)
            z = (weights * H_stack).sum(dim=1)
        elif self.fusion == "tri_channel":
            h_bridge = scale_reps[0]
            if self.num_scales > 1:
                h_pruned = sum(
                    self.scale_weights[k] * scale_reps[k + 1]
                    for k in range(self.num_scales - 1)
                )
            else:
                h_pruned = h_bridge
            z = torch.cat([h_ego, h_bridge, h_pruned], dim=-1)
        else:
            z = torch.cat([h_ego] + scale_reps, dim=-1)

        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.classifier(z)
