# 结果记录

实验结果同时保留机器可读数据、配置和代码版本信息，汇总表与图表由这些文件生成。

## 基线结果目录

```text
results/cora_baseline_v1/
├── config_snapshot.json
├── source_sha256.json
├── runs.csv
├── summary.csv
├── summary.json
├── graph_gain.csv
├── mlp/
│   └── seed_XX/
│       ├── history.csv
│       ├── best.pt
│       └── run.json
└── gcn/
    └── seed_XX/
        ├── history.csv
        ├── best.pt
        └── run.json
```

仓库包含训练历史、运行记录和汇总文件。`best.pt` 通过 [v0.1.0 Release](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/tag/v0.1.0) 分发。

## 单次运行记录

`run.json` 包含以下信息：

| 字段 | 内容 |
|---|---|
| `experiment` | 实验名称 |
| `model` | MLP、GCN 或后续加入的模型 |
| `dataset` / `split` | 数据集与公开划分 |
| `split_counts` | 各划分的节点数 |
| `seed` | 训练种子 |
| `code_version` | 运行时的 commit |
| `source_sha256` | 关键源码文件的 SHA-256 |
| `config` | 模型与训练配置 |
| `selection` | 验证集选模规则 |
| `best_epoch` / `stopped_epoch` | 选模与停止轮次 |
| `parameter_count` | 模型参数量 |
| `best_val_metrics` | 最佳验证指标 |
| `final_test_metrics` | 恢复最佳状态后的最终测试指标 |
| `history_file` | 逐轮历史文件 |
| `checkpoint_file` | 最佳模型检查点 |

深度、重连或扰动实验在配置中增加各自参数，不改变公共结果字段。

## 逐轮历史

`history.csv` 使用固定字段：

```text
epoch,train_loss,val_loss,val_accuracy,val_macro_f1
```

逐轮 `train_loss` 对应参数更新前，验证指标对应参数更新后。保存函数为 `src.results` 中的 `save_history()`、`save_json()` 和 `write_csv()`。

## 汇总文件

| 文件 | 内容 |
|---|---|
| `runs.csv` | 所有模型和种子的单次运行指标 |
| `summary.csv` / `summary.json` | 各模型的均值与样本标准差 |
| `graph_gain.csv` | 相同种子的 GCN − MLP 配对差值 |

其他实验使用独立目录：

```text
results/
├── cora_baseline_v1/
├── oversmoothing/
├── heterophily/
└── robustness/
```

每次运行保存配置、逐轮历史和单次运行记录；需要复用模型时保存最佳检查点。汇总脚本读取各次运行文件生成表格和图。

## 重新生成与审计

基线脚本不会覆盖已有正式结果。重新运行前，先将原目录保留为参照：

```bash
mv results/cora_baseline_v1 results/cora_baseline_v1_reference
python -m experiments.a04_run_baselines
```

具备完整检查点后，运行：

```bash
python -m experiments.a05_verify_baselines
```

审计包括：

- 20 个运行记录、配置、训练历史和检查点的一致性
- 最佳验证状态与最终测试指标的一致性
- 汇总均值、样本标准差和图结构收益
- MLP 与 GCN 的参数量检查
- 种子 1 的逐轮训练与验证历史复现

审计不修改已有正式结果。
