import torch

from src.data import load_cora
from src.runner import (
    RunConfig,
    evaluate,
    freeze_model,
    get_representations,
    train_model,
)


def main() -> None:
    """用三轮训练和验证集检查公共 API 的调用方式。"""
    data = load_cora()
    config = RunConfig(max_epochs=3, patience=3)

    for model_name in ("mlp", "gcn"):
        result = train_model(
            model_name=model_name,
            data=data,
            config=config,
            seed=1,
            device="cpu",
        )
        logits, representations = get_representations(result.model, data)
        assert logits.shape == (data.num_nodes, 7)
        assert len(representations) == 2
        assert representations[0].shape == (data.num_nodes, 64)

        model = freeze_model(result.model)
        assert all(not parameter.requires_grad for parameter in model.parameters())
        val_metrics = evaluate(
            model,
            data,
            mask=data.val_mask,
            x=data.x.clone(),
            edge_index=data.edge_index.clone(),
        )

        print(
            f"{model_name}: best_epoch={result.best_epoch}, "
            f"val_accuracy={val_metrics['accuracy']:.4f}, "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}, "
            f"representations={[tuple(item.shape) for item in representations]}"
        )

    print("公共接口三轮调试通过；本脚本未执行测试集评估。")


if __name__ == "__main__":
    torch.manual_seed(1)
    main()
