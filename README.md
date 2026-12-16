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

## 第 6、7 章实验结果

在相同的 Cora 公开划分和训练种子 1–10 下，八层 GCN 的测试准确率为 76.81%，比两层低 3.80 个百分点。八层模型的隐藏层边余弦逐层升高，末隐藏层的全图归一化离散度却高于四层。现有证据不足以把性能下降单独归因于过平滑。

对原图进行无标签、逐节点度守恒的重连，在每张新图上重训两层 GCN。以相同训练种子的 MLP 为参照，目标交换强度从 0.25 增至 0.50 时，测试准确率收益从 +7.32 变为 −8.82 个百分点。此时校正同质性仍为正。每个非零档位包含 3 张图，每张图训练 10 次。

- [第 6、7 章正文与十张图](docs/b_chapters_6_7.md)
- [深度实验汇总 CSV](docs/b_results/T6_depth.csv) 和 [重连实验汇总 CSV](docs/b_results/T7_rewiring.csv)
- [复现步骤与字段说明](docs/b_handoff.md) 和 [图表统计口径](docs/b_p4_figures.md)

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

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

首次运行时，PyTorch Geometric 会将 Cora 数据准备到 `data/Planetoid/Cora`。

运行公共接口示例：

```bash
python -m experiments.a03_check_public_api
```

运行测试：

```bash
python -m unittest discover -s tests -v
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

- [公共 API](docs/api.md)：数据、训练、评估、检查点与层间表示
- [实验设计](docs/experiments.md)：基线、过平滑、异配和随机扰动
- [结果记录](docs/results.md)：目录结构、结果字段与复现审计

## 项目结构

```text
configs/       实验配置
src/           数据、模型、训练评估和结果保存
experiments/   可重复运行的实验入口
tests/         自动化测试
docs/          接口与实验文档
results/       基线记录与本地实验输出
```

## 开发进度

- [x] Cora 数据与公开划分
- [x] MLP、GCN 基线与统一实验框架
- [x] 结果保存、检查点和复现审计
- [x] 过平滑与异配实验
- [ ] 随机删边、随机加边和特征遮蔽实验
- [ ] 汇总图表与实验报告
