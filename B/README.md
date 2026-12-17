# Cora 过平滑与度守恒重连实验

在相同的 Cora 公开划分和训练种子 1–10 下，八层 GCN 的测试准确率为 76.81%，比两层低 3.80 个百分点。八层模型的隐藏层边余弦逐层升高，末隐藏层的全图归一化离散度却高于四层。现有证据不足以把性能下降单独归因于过平滑。

对原图进行无标签、逐节点度守恒的重连，在每张新图上重训两层 GCN。以相同训练种子的 MLP 为参照，目标交换强度从 0.25 增至 0.50 时，测试准确率收益从 +7.32 变为 −8.82 个百分点。此时校正同质性仍为正。每个非零档位包含 3 张图，每张图训练 10 次。

- [第 6、7 章正文与十张图](docs/b_chapters_6_7.md)
- [深度实验汇总 CSV](results/T6_depth.csv) 和 [重连实验汇总 CSV](results/T7_rewiring.csv)
- [复现步骤与字段说明](docs/reproduction.md) 和 [图表统计口径](docs/figures.md)

## 方法与核验

- [基线复核与跨平台误差](docs/baseline.md)
- [深度实验与表示变化](docs/depth.md)
- [固定传播与重连图构造](docs/propagation_and_rewiring.md)
- [重连实验与图结构收益](docs/rewiring.md)

所有命令从仓库根目录运行。实验使用仓库的公共数据加载、训练、评估和结果保存接口。配置位于 `B/configs/`，分析函数、实验入口和测试分别位于 `B/analysis/`、`B/experiments/` 和 `B/tests/`。
