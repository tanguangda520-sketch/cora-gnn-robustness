import torch
from torch import nn
from torch_geometric.data import Data

from src.data import load_cora
from src.metrics import compute_metrics
from src.models.mlp import MLP

SEED = 1
NUM_CLASSES = 7


@torch.no_grad()
def evaluate_validation(
    model: MLP,
    data: Data,
) -> dict[str, float]:
    """关闭 Dropout 和梯度记录，只使用验证节点标签计算指标。"""
    model.eval()
    logits = model(data.x)
    val_logits = logits[data.val_mask]
    val_y = data.y[data.val_mask]
    return compute_metrics(val_logits, val_y, NUM_CLASSES)


def main() -> None:
    # 固定随机种子，便于复现本次参数初始化与 Dropout。
    torch.manual_seed(SEED)

    data = load_cora()

    model = MLP(
        in_dim=data.num_node_features,
        hidden_dim=64,
        out_dim=NUM_CLASSES,
        dropout=0.5,
    )
    # 交叉熵直接接收 logits 和整数类别标签。
    criterion = nn.CrossEntropyLoss()
    # Adam 在 optimizer.step() 时读取梯度并更新参数。
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01,
    )

    # 前向传播：用 train_mask 中节点的标签计算训练损失。
    model.train()
    logits = model(data.x)
    train_logits = logits[data.train_mask]
    train_y = data.y[data.train_mask]
    loss = criterion(train_logits, train_y)

    print("全部节点 logits 形状：", tuple(logits.shape))
    print("训练节点 logits 形状：", tuple(train_logits.shape))
    print("训练节点标签形状：", tuple(train_y.shape))
    print("训练损失：", loss.item())
    print("损失是否需要梯度：", loss.requires_grad)

    # 清除旧梯度，再由 autograd 计算本次梯度。
    optimizer.zero_grad()
    loss.backward()

    first_parameter = next(model.parameters())
    if first_parameter.grad is None:
        raise RuntimeError("第一个参数没有梯度，请检查计算图。")

    print("第一个参数的梯度形状：", tuple(first_parameter.grad.shape))
    print(
        "第一个参数的梯度是否含非零值：",
        bool(torch.any(first_parameter.grad != 0).item()),
    )

    # 保存更新前的参数副本，确认 optimizer.step() 确实修改了权重。
    weight_before = first_parameter.detach().clone()
    optimizer.step()
    weight_changed = not torch.equal(weight_before, first_parameter.detach())
    print("第一个参数是否在更新后发生变化：", weight_changed)

    if not weight_changed:
        raise RuntimeError("参数未发生变化，请检查梯度与优化器。")

    # 观察一次验证指标。
    val_metrics = evaluate_validation(model, data)
    print("验证节点数量：", data.val_mask.sum().item())
    print(f"验证 Accuracy：{val_metrics['accuracy']:.4f}")
    print(f"验证 Macro-F1：{val_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

