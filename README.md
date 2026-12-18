# Cora GNN Robustness

基于 PyTorch 和 PyTorch Geometric 的 Cora 节点分类实验。项目比较 MLP 与 GCN，并研究图结构在过平滑、异配和随机扰动下对模型表现的影响。

## 基线结果

在 Cora Planetoid public split 上，使用相同的数据划分、训练配置和随机种子训练两层 MLP 与 GCN。以下为种子 1—10 的均值 ± 样本标准差：

| 模型 | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| MLP | 0.5950 ± 0.0126 | 0.5875 ± 0.0121 | 0.5723 ± 0.0149 | 0.5578 ± 0.0138 |
| GCN | 0.7902 ± 0.0091 | 0.7795 ± 0.0087 | 0.8061 ± 0.0076 | 0.7979 ± 0.0084 |
| GCN − MLP | 0.1952 ± 0.0185 | 0.1921 ± 0.0175 | 0.2338 ± 0.0161 | 0.2402 ± 0.0163 |

训练使用 train 标签，验证集用于选模，恢复最佳验证状态后再计算测试指标。两种模型的参数量相同。

完整汇总见 [`results/cora_baseline_v1/summary.json`](results/cora_baseline_v1/summary.json)，基线检查点见 [v0.1.0 Release](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/tag/v0.1.0)。

## 深度、重连与随机扰动

- **深度与重连**：八层 GCN 的测试准确率为 76.81%，比两层低 3.80 个百分点；度守恒重连实验进一步比较了图结构变化带来的模型收益。实验包含表示分析、十张图和汇总表。[查看 B 的结果](B/README.md)
- **随机扰动**：冻结干净模型后，分别施加随机删边、随机加边和特征遮蔽。20% 随机加边使 GCN 的测试 Accuracy 平均下降 2.90 个百分点；MLP 不受纯边扰动影响，但 20% 特征遮蔽使其 Accuracy 平均下降 3.44 个百分点。[查看 C 的结果与曲线](C/README.md)

## 已实现

- 两层 MLP 与可配置层数的 GCN
- 统一的训练、验证选模和测试评估流程
- Accuracy 与 Macro-F1 指标
- 逐轮训练历史、配置快照和代码指纹记录
- 最佳模型检查点的保存与加载
- 自定义节点特征和图结构评估
- GCN 层间表示提取
- 基线结果审计与种子复现检查

## 快速开始

需要 Python 3.12。

```bash
git clone https://github.com/tanguangda520-sketch/cora-gnn-robustness.git
cd cora-gnn-robustness

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt -r B/requirements.txt
```

首次运行时，PyTorch Geometric 会将 Cora 数据准备到 `data/Planetoid/Cora`。

运行公共接口示例：

```bash
python -m experiments.a03_check_public_api
```

运行测试：

```bash
python -m unittest discover -v
```

## 复现基线

基线配置位于 `configs/baseline.json`，包括隐藏维、层数、Dropout、优化器、训练轮数、early stopping 和种子列表。

仓库已经包含基线结果。重新生成前，将原结果目录保留为参照：

```bash
mv results/cora_baseline_v1 results/cora_baseline_v1_reference
python -m experiments.a04_run_baselines
```

脚本会依次完成两种模型、十个种子的训练与评估，并保存逐轮历史、检查点、单次运行记录和汇总表。已有正式结果目录时，脚本会停止而不是覆盖。

具备完整检查点后，可以运行结果审计：

```bash
python -m experiments.a05_verify_baselines
```

审计会核对 20 个运行记录、最佳验证状态、汇总数值和图结构收益，并重新训练种子 1，检查逐轮历史是否一致。

## 文档

- [过平滑与重连实验复现指南](B/docs/reproduction.md) · [第 6、7 章结果与图表](B/README.md)
- [随机扰动实验设置、结果与复现](C/README.md)
- [公共 API](docs/api.md)：数据、训练、评估、检查点与层间表示
- [实验设计](docs/experiments.md)：基线、过平滑、异配和随机扰动
- [结果记录](docs/results.md)：目录结构、结果字段与复现审计

## 项目结构

```text
configs/       基线实验配置
src/           公共数据、模型、训练评估和结果保存
experiments/   基线与公共接口实验入口
tests/         公共接口和指标测试
docs/          公共接口与实验文档
results/       基线历史、单次运行记录和汇总结果
B/             深度、表示分析、度守恒重连及图表
C/             随机扰动、鲁棒性结果及图表
```

## 开发进度

- [x] Cora 数据与公开划分
- [x] MLP、GCN 基线与统一实验框架
- [x] 结果保存、检查点和复现审计
- [x] 过平滑与异配实验
- [x] 随机删边、随机加边和特征遮蔽实验
- [x] 实验汇总图表
- [ ] 综合实验报告与汇报
