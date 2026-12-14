import torch
from torch import nn
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    """使用归一化邻接传播的 GCN，默认两个 GCNConv 层。"""

    uses_graph = True

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("GCN 的 num_layers 至少为 2。")

        convs = []
        current_dim = in_dim
        for layer_index in range(num_layers):
            next_dim = out_dim if layer_index == num_layers - 1 else hidden_dim
            convs.append(GCNConv(current_dim, next_dim))
            current_dim = next_dim

        self.convs = nn.ModuleList(convs)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_embeddings: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """返回 logits；需要时返回各传播层之后的节点表示。"""
        embeddings = []
        last_index = len(self.convs) - 1

        for layer_index, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if layer_index != last_index:
                x = self.relu(x)
                x = self.dropout(x)
            embeddings.append(x)

        if return_embeddings:
            return x, embeddings
        return x
