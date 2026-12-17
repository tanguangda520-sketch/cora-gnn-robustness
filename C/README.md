# 随机扰动鲁棒性

在干净 Cora 上训练好的两层 MLP、GCN 中加载最佳验证状态，冻结参数后评估随机删边、随机加边和特征遮蔽。模型不会在扰动输入上重新训练。

## 实验设置

- 数据：Cora Planetoid public split，扰动作用于整张输入图，指标在 `test_mask` 上计算。
- 基线：[`v0.1.0`](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/tag/v0.1.0) 的 20 个两层模型检查点。
- 扰动比例：0、0.05、0.10、0.20；0 作为干净输入对照。
- 模型种子：1—10；扰动种子：1001—1003。
- 指标：Accuracy、Macro-F1，以及与同模型、同训练种子的干净输入之间的配对差值。

删边和加边以无向边对为单位，两个方向同步变化。加边排除自环、已有边和重复边。特征遮蔽按固定概率将输入特征元素置零。

## 结果

下表为 20% 扰动下，相对同模型、同训练种子干净输入的平均变化，单位为百分点。

| 模型 | 扰动 | Accuracy 变化 | Macro-F1 变化 |
|---|---|---:|---:|
| MLP | 随机删边 | 0.00 | 0.00 |
| MLP | 随机加边 | 0.00 | 0.00 |
| MLP | 特征遮蔽 | -3.44 | -3.39 |
| GCN | 随机删边 | -1.54 | -1.63 |
| GCN | 随机加边 | -2.90 | -2.87 |
| GCN | 特征遮蔽 | -0.78 | -0.86 |

MLP 不读取图结构，因此纯边扰动不会改变其输出。GCN 在三类扰动中均出现平均性能下降，其中随机加边的影响最大。

![随机扰动鲁棒性曲线](figures/robustness_curves.png)

## 复现

从 Release 下载 `cora_baseline_v1_checkpoints.zip`，解压到仓库根目录，使检查点位于 `results/cora_baseline_v1/{mlp,gcn}/seed_XX/best.pt`。

先用一个模型种子和一个扰动种子检查流程：

```bash
python -m C.experiments.c01_robustness \
  --train-seeds 1 --perturb-seeds 1001 \
  --output-dir C/results/robustness_smoke
```

运行完整实验并重新绘图：

```bash
python -m C.experiments.c01_robustness
python -m C.experiments.c02_figures
```

运行测试：

```bash
python -m unittest discover -s C/tests -v
```

## 文件

- `analysis/perturbations.py`：确定性删边、加边和特征遮蔽。
- `experiments/c01_robustness.py`：冻结模型评估与汇总。
- `experiments/c02_figures.py`：从汇总表绘制鲁棒性曲线。
- `results/robustness/runs.csv`：560 条逐次评估记录，包括 20 条干净对照和 540 条扰动结果。
- `results/robustness/summary.csv`：按模型、扰动类型和比例汇总的均值与样本标准差。
- `figures/robustness_curves.png`：相对干净输入的指标变化，阴影为跨种子样本标准差。
