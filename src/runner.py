import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data

from src.data import inspect_masks
from src.metrics import compute_metrics
from src.models.gcn import GCN
from src.models.mlp import MLP


@dataclass(frozen=True)
class RunConfig:
    """一个模型在一次正式运行中使用的固定配置。"""

    hidden_dim: int = 64
    dropout: float = 0.5
    num_layers: int = 2
    lr: float = 0.01
    weight_decay: float = 0.0005
    max_epochs: int = 200
    patience: int = 50

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0 or self.num_layers < 2:
            raise ValueError("hidden_dim 必须大于 0，num_layers 至少为 2。")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout 必须位于 [0, 1)。")
        if self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("lr 必须大于 0，weight_decay 不能为负数。")
        if self.max_epochs <= 0 or self.patience <= 0:
            raise ValueError("max_epochs 和 patience 必须大于 0。")


@dataclass
class TrainingResult:
    """训练结束后已恢复最佳验证状态的模型及其历史。"""

    model: nn.Module
    model_name: str
    config: RunConfig
    history: list[dict[str, float | int]]
    best_epoch: int
    stopped_epoch: int
    best_val_metrics: dict[str, float]


def set_seed(seed: int) -> None:
    """固定当前运行使用的 Python、NumPy 和 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_model(
    model_name: str,
    in_dim: int,
    out_dim: int,
    config: RunConfig,
) -> nn.Module:
    """通过统一入口创建 MLP 或 GCN。"""
    name = model_name.lower()
    if name == "mlp":
        return MLP(
            in_dim=in_dim,
            hidden_dim=config.hidden_dim,
            out_dim=out_dim,
            dropout=config.dropout,
        )
    if name == "gcn":
        return GCN(
            in_dim=in_dim,
            hidden_dim=config.hidden_dim,
            out_dim=out_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
        )
    raise ValueError(f"不支持的模型：{model_name}")


def forward_model(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """统一处理 MLP(x) 与 GCN(x, edge_index) 的前向签名差异。"""
    if getattr(model, "uses_graph", False):
        if edge_index is None:
            raise ValueError("图模型需要 edge_index。")
        return model(x, edge_index)
    return model(x)


def _prepare_inputs(
    model: nn.Module,
    data: Data,
    x: torch.Tensor | None,
    edge_index: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.device]:
    device = next(model.parameters()).device
    model_x = (data.x if x is None else x).to(device)
    model_edge_index = (
        data.edge_index if edge_index is None else edge_index
    ).to(device)
    y = data.y.to(device)
    return model_x, model_edge_index, y, device


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data: Data,
    mask: torch.Tensor,
    x: torch.Tensor | None = None,
    edge_index: torch.Tensor | None = None,
) -> dict[str, float]:
    """在指定 mask 上评估；可传入新特征或新边，不修改原始 Data。"""
    was_training = model.training
    model.eval()
    try:
        model_x, model_edge_index, y, device = _prepare_inputs(
            model, data, x, edge_index
        )
        model_mask = mask.to(device)
        logits = forward_model(model, model_x, model_edge_index)
        selected_logits = logits[model_mask]
        selected_y = y[model_mask]
        loss = F.cross_entropy(selected_logits, selected_y).item()
        metrics = compute_metrics(
            selected_logits,
            selected_y,
            num_classes=logits.shape[1],
        )
        return {"loss": loss, **metrics}
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def get_representations(
    model: nn.Module,
    data: Data,
    x: torch.Tensor | None = None,
    edge_index: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """提取各层表示，供过平滑分析；默认不修改模型或输入图。"""
    was_training = model.training
    model.eval()
    try:
        model_x, model_edge_index, _, _ = _prepare_inputs(
            model, data, x, edge_index
        )
        if getattr(model, "uses_graph", False):
            return model(model_x, model_edge_index, return_embeddings=True)
        return model(model_x, return_embeddings=True)
    finally:
        if was_training:
            model.train()


def freeze_model(model: nn.Module) -> nn.Module:
    """切换到评估状态并冻结全部参数，供测试时扰动评估使用。"""
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def train_model(
    model_name: str,
    data: Data,
    config: RunConfig,
    seed: int,
    device: str | torch.device = "cpu",
) -> TrainingResult:
    """只使用训练标签优化、验证标签选模，不执行最终测试。"""
    inspect_masks(data)
    set_seed(seed)
    device = torch.device(device)
    model = create_model(
        model_name=model_name,
        in_dim=data.num_node_features,
        out_dim=7,
        config=config,
    ).to(device)

    x = data.x.to(device)
    y = data.y.to(device)
    edge_index = data.edge_index.to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    history = []
    best_epoch = 0
    best_key = (-float("inf"), -float("inf"))
    best_val_metrics = {}
    best_state = None
    epochs_without_improvement = 0
    stopped_epoch = 0

    for epoch in range(1, config.max_epochs + 1):
        stopped_epoch = epoch
        model.train()
        optimizer.zero_grad()
        logits = forward_model(model, x, edge_index)
        train_loss = F.cross_entropy(logits[train_mask], y[train_mask])
        train_loss.backward()
        optimizer.step()

        # train_loss 是本次更新前的训练目标；验证指标对应更新后的模型。
        val_metrics = evaluate(
            model,
            data,
            mask=val_mask,
            x=x,
            edge_index=edge_index,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss.item(),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        # 预先固定：Macro-F1 为主，Accuracy 打破平局；严格大于保留较早 epoch。
        candidate_key = (val_metrics["macro_f1"], val_metrics["accuracy"])
        if candidate_key > best_key:
            best_key = candidate_key
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("训练结束但没有可用的最佳验证状态。")

    model.load_state_dict(best_state)
    model.eval()
    return TrainingResult(
        model=model,
        model_name=model_name,
        config=config,
        history=history,
        best_epoch=best_epoch,
        stopped_epoch=stopped_epoch,
        best_val_metrics=best_val_metrics,
    )


def save_checkpoint(
    path: str | Path,
    result: TrainingResult,
    in_dim: int,
    out_dim: int,
) -> None:
    """保存最佳验证状态及重建模型所需的完整配置。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: parameter.detach().cpu().clone()
        for name, parameter in result.model.state_dict().items()
    }
    torch.save(
        {
            "format_version": 1,
            "model_name": result.model_name,
            "in_dim": in_dim,
            "out_dim": out_dim,
            "run_config": asdict(result.config),
            "best_epoch": result.best_epoch,
            "best_val_metrics": result.best_val_metrics,
            "state_dict": state_dict,
        },
        path,
    )


def load_best_model(
    path: str | Path,
    device: str | torch.device = "cpu",
    freeze: bool = True,
) -> tuple[nn.Module, dict]:
    """从最佳验证检查点重建模型；默认直接冻结用于评估。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = RunConfig(**checkpoint["run_config"])
    model = create_model(
        model_name=checkpoint["model_name"],
        in_dim=checkpoint["in_dim"],
        out_dim=checkpoint["out_dim"],
        config=config,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    if freeze:
        freeze_model(model)
    else:
        model.eval()

    metadata = {
        key: value for key, value in checkpoint.items() if key != "state_dict"
    }
    return model, metadata
