import torch
from torch import nn


class MLP(nn.Module):
    """用于节点特征分类的两层 MLP，不使用图结构。"""

    uses_graph = False

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_embeddings: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """返回 logits；需要时表示提取隐藏层和输出层表示。"""
        hidden = self.net[0](x)
        hidden = self.net[1](hidden)
        hidden = self.net[2](hidden)
        logits = self.net[3](hidden)

        if return_embeddings:
            return logits, [hidden, logits]
        return logits