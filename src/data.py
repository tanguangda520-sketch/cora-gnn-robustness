from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid


# 当前文件位于 lsthomework/src/data.py。
# parents[1] 对应 lsthomework 项目目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "Planetoid"


def load_cora() -> Data:
    """从统一位置加载 Cora，并返回整张引用图。"""
    dataset = Planetoid(
        root=str(DATA_ROOT),
        name="Cora",
    )
    data = dataset[0]
    inspect_masks(data)
    return data


def inspect_masks(data: Data) -> dict[str, int]:
    """检查 mask 的形状和互斥性，并返回各划分的节点数。"""
    masks = {
        "train": data.train_mask,
        "val": data.val_mask,
        "test": data.test_mask,
    }

    for name, mask in masks.items():
        if mask.shape != (data.num_nodes,):
            raise ValueError(
                f"{name}_mask 形状错误："
                f"期望 {(data.num_nodes,)}，实际 {tuple(mask.shape)}"
            )

        if mask.dtype != torch.bool:
            raise TypeError(
                f"{name}_mask 应为布尔类型，实际为 {mask.dtype}"
            )

    train = masks["train"]
    val = masks["val"]
    test = masks["test"]

    overlap = (train & val) | (train & test) | (val & test)
    overlap_count = int(overlap.sum())

    if overlap_count > 0:
        raise ValueError(
            f"训练、验证、测试 mask 存在 {overlap_count} 个重叠节点"
        )

    used = train | val | test
    unused = ~used

    return {
        "train": int(train.sum()),
        "val": int(val.sum()),
        "test": int(test.sum()),
        "unused": int(unused.sum()),
    }


if __name__ == "__main__":
    # 直接运行本文件时，进行一次最小自检。
    data = load_cora()
    split_counts = inspect_masks(data)

    print("Cora 加载成功：")
    print(data)

    print("\n各划分节点数：")
    for name, count in split_counts.items():
        print(f"{name}: {count}")
