import torch


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> dict[str, float]:
    """根据 logits 计算 Accuracy 和 Macro-F1，不需要先计算 softmax。"""
    if logits.ndim != 2:
        raise ValueError("logits 必须是 [N, C] 的二维张量。")
    if targets.ndim != 1:
        raise ValueError("targets 必须是 [N] 的一维整数标签。")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("logits 与 targets 的样本数必须一致。")
    if targets.numel() == 0:
        raise ValueError("不能对空标签集合计算指标。")
    if num_classes <= 0 or logits.shape[1] != num_classes:
        raise ValueError("num_classes 必须与 logits 的类别维一致且大于 0。")

    predictions = logits.argmax(dim=1)
    accuracy = (predictions == targets).to(torch.float32).mean().item()

    f1_per_class = []
    for class_id in range(num_classes):
        true_positive = (
            (predictions == class_id) & (targets == class_id)
        ).sum().to(torch.float32)
        false_positive = (
            (predictions == class_id) & (targets != class_id)
        ).sum().to(torch.float32)
        false_negative = (
            (predictions != class_id) & (targets == class_id)
        ).sum().to(torch.float32)

        denominator = 2 * true_positive + false_positive + false_negative
        f1 = torch.where(
            denominator > 0,
            2 * true_positive / denominator.clamp_min(1),
            torch.zeros_like(denominator),
        )
        f1_per_class.append(f1)

    macro_f1 = torch.stack(f1_per_class).mean().item()
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }
