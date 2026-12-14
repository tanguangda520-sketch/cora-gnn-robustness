# 公共 API

项目的数据加载、模型训练、评估、表示提取和结果保存入口。示例均从项目根目录运行。

## 模块组成

| 文件 | 内容 |
|---|---|
| `src/data.py` | Cora 加载与公开 mask 检查 |
| `src/models/mlp.py` | 两层 MLP |
| `src/models/gcn.py` | GCN 与层间表示 |
| `src/runner.py` | 训练、选模、评估、冻结和检查点 |
| `src/metrics.py` | Accuracy、Macro-F1 |
| `src/results.py` | CSV、JSON、训练历史与代码指纹 |
| `configs/baseline.json` | 基线配置 |

## 训练模型

```python
from src.data import load_cora
from src.runner import RunConfig, train_model

data = load_cora()
config = RunConfig(
    hidden_dim=64,
    num_layers=2,
    dropout=0.5,
    lr=0.01,
    weight_decay=0.0005,
    max_epochs=200,
    patience=50,
)
result = train_model("gcn", data, config, seed=1, device="cpu")

print(result.best_epoch)
print(result.best_val_metrics)
print(result.history)
```

模型名支持 `"mlp"` 和 `"gcn"`。GCN 的层数由 `num_layers` 控制。

`train_model()` 使用训练集计算损失，并根据 Val Macro-F1 选择最佳 epoch；Macro-F1 相同时比较 Val Accuracy。返回的 `TrainingResult` 包含：

| 字段 | 内容 |
|---|---|
| `model` | 已恢复最佳验证状态的模型 |
| `model_name` | 模型名称 |
| `config` | 本次运行配置 |
| `history` | 逐轮训练与验证历史 |
| `best_epoch` | 最佳验证轮次 |
| `stopped_epoch` | 实际停止轮次 |
| `best_val_metrics` | 最佳验证指标 |

训练函数不执行测试集评估。

## 评估模型

```python
from src.runner import evaluate

metrics = evaluate(result.model, data, mask=data.test_mask)
print(metrics)
```

返回字典包含 `loss`、`accuracy` 和 `macro_f1`。可以分别传入 `train_mask`、`val_mask` 或 `test_mask`。

### 使用新的特征或图结构

```python
new_x = data.x.clone()
new_edge_index = data.edge_index.clone()

metrics = evaluate(
    result.model,
    data,
    mask=data.test_mask,
    x=new_x,
    edge_index=new_edge_index,
)
```

`evaluate()` 在副本参数上使用新输入，不修改原始 `Data`。MLP 只读取特征，GCN 同时读取特征和 `edge_index`。

只需计算 logits 时，可以使用统一前向接口：

```python
from src.runner import forward_model

logits = forward_model(result.model, data.x, data.edge_index)
```

## 加载检查点

从 [v0.1.0 Release](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/tag/v0.1.0) 下载并解压基线检查点后：

```python
from src.data import load_cora
from src.runner import evaluate, load_best_model

data = load_cora()
model, metadata = load_best_model(
    "results/cora_baseline_v1/gcn/seed_01/best.pt",
    device="cpu",
    freeze=True,
)
val_metrics = evaluate(model, data, mask=data.val_mask)
```

`load_best_model()` 根据检查点中的模型名称、输入维度和训练配置重建模型。`freeze=True` 会切换评估状态，并将所有参数的 `requires_grad` 设为 `False`。

保存训练结果时使用：

```python
from src.runner import save_checkpoint

save_checkpoint(
    "results/example/gcn/seed_01/best.pt",
    result,
    in_dim=data.num_node_features,
    out_dim=7,
)
```

## 提取层间表示

```python
from src.runner import get_representations

logits, representations = get_representations(result.model, data)
```

两层模型返回形状为 `[2708, 64]` 的隐藏表示和形状为 `[2708, 7]` 的输出表示。增加 GCN 层数后，表示列表随传播层数变化。表示提取使用评估模式并关闭梯度记录。

## 保存结果

```python
from src.results import save_history, save_json, write_csv

save_history("results/example/history.csv", result.history)
save_json("results/example/config.json", {"seed": 1, "model": "gcn"})
write_csv("results/example/metrics.csv", [metrics])
```

`save_history()` 固定使用以下字段：

```text
epoch,train_loss,val_loss,val_accuracy,val_macro_f1
```

结果目录和单次运行记录见 [结果记录](results.md)。

## 检查示例

```bash
python -m unittest discover -s tests -v
python -m experiments.a03_check_public_api
```

公共 API 示例使用三轮训练检查两种模型、层间表示、冻结和新输入评估，不执行测试集评估。
