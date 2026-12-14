import torch

from src.data import load_cora
from src.models.mlp import MLP


def main() -> None:
    # 1. 通过统一入口加载 Cora 数据。
    data = load_cora()

    # Cora 数据集规定的类别数.
    num_classes = 7

    # 2. 根据数据维度创建模型。
    model = MLP(
        in_dim=data.num_node_features,
        hidden_dim=64,
        out_dim=num_classes,
        dropout=0.5,
    )

    # 3. 切换到评估状态，关闭 Dropout 的随机丢弃行为。
    model.eval()

    # 4. 做前向计算。
    with torch.no_grad():
        logits = model(data.x)

    # 5. 检查每个节点是否都输出了 7 个类别分数。
    expected_shape = (data.num_nodes, num_classes)
    actual_shape = tuple(logits.shape)

    if actual_shape != expected_shape:
        raise RuntimeError(
            f"输出形状错误：期望 {expected_shape}，实际 {actual_shape}"
        )

    print("模型结构：")
    print(model)

    print("\n输入特征形状：", tuple(data.x.shape))
    print("模型输出形状：", actual_shape)
    print("输出形状检查通过")

    print("\n前两个节点的 logits（随机初始化，用于检查）：")
    print(logits[:2])


if __name__ == "__main__":
    main()