# 实验设计

项目研究图结构在什么条件下帮助节点分类，以及这种收益在深度增加、同质性变化和随机扰动下如何变化。

## 数据与任务

实验使用 Cora 学术文献网络，目标是将论文节点分到 7 个主题类别。

| 项目 | 数值或含义 |
|---|---|
| 节点 | 2708 篇论文 |
| 节点特征 | 1433 维词袋向量 |
| 类别 | 7 |
| `edge_index` | 形状 `[2, 10556]` 的 COO 边列表 |
| train | 140 个节点 |
| val | 500 个节点 |
| test | 1000 个节点 |
| unused | 1068 个节点 |

`dataset[0]` 是一整张引用图。训练采用直推式节点分类：模型输入包含全图特征和边，损失只在 `train_mask` 节点上计算。unused 节点参与图传播，其标签不进入训练、选模或测试。

所有实验使用 `load_cora()` 和同一组公开 mask。修改图结构或节点特征时，通过函数参数传入新输入，节点顺序和 mask 保持不变。

| 数据 | 用途 |
|---|---|
| `train_mask` 对应的 y | 计算训练损失 |
| `val_mask` 对应的 y | 选择超参数、最佳 epoch 和实验配置 |
| `test_mask` 对应的 y | 配置锁定后的最终评估 |

## 指标与比较方式

分类指标使用 Accuracy 和 Macro-F1。对每个类别 c：

```text
F1_c = 2TP_c / (2TP_c + FP_c + FN_c)
Macro-F1 = (1 / C) * sum_c F1_c
```

评估直接对 logits 使用 `argmax`，实现位于 `src/metrics.py`。

模型比较保留相同训练种子的配对关系：

```text
Delta_m = Metric_m(GCN) - Metric_m(MLP)
```

报告差值时同时写明指标、数据划分和图结构条件。

随机性分为两类记录：`train_seed` 管理模型初始化和训练，`perturb_seed` 管理图重连或输入扰动。正式基线使用训练种子 1—10，不根据测试结果调整种子列表。

## 基线实验

| 项目 | 设置 |
|---|---|
| 数据划分 | Cora / Planetoid public split |
| 隐藏维 | 64 |
| 层数 | 2 |
| Dropout | 0.5 |
| 优化器 | Adam |
| 学习率 | 0.01 |
| Weight decay | 0.0005 |
| 最大训练轮数 | 200 |
| Early stopping patience | 50 |
| 选模指标 | Val Macro-F1，Val Accuracy 打破平局 |
| 训练种子 | 1—10 |
| 运行设备 | CPU |

MLP 与 GCN 使用相同划分、种子、优化器配置和训练预算，参数量相同。每次运行先恢复最佳验证状态，再计算一次最终测试指标。

基线结果见 [项目首页](../README.md#基线结果)，完整数值见 `results/cora_baseline_v1/summary.json`。

## 过平滑实验

### 目标

研究 GCN 深度增加后，节点表示是否趋于一致，以及这种变化与训练、验证表现之间的关系。性能、表示和训练状态需要结合分析。

### 深度序列

起始深度为 `2、4、8`，需要观察更深层的饱和现象时增加 `16`。除 `num_layers` 外，沿用基线的数据、隐藏维、Dropout、优化器和训练种子。

```python
from src.data import load_cora
from src.runner import RunConfig, get_representations, train_model

data = load_cora()
config = RunConfig(num_layers=4)
result = train_model("gcn", data, config, seed=1, device="cpu")
logits, representations = get_representations(result.model, data)
```

每个深度记录逐轮 `train_loss`、Val Accuracy、Val Macro-F1、最佳 epoch 和停止 epoch。训练曲线用于区分欠训练、过拟合和优化困难。

### 表示指标

对最佳模型调用 `get_representations()`，保存层号、表示形状和统计指标。表示统计先用于验证流程，最终测试分析使用锁定配置。

起始统计量包括：

- **表示离散程度**：计算每层节点表示相对全局均值的平均平方距离。数值趋近 0，表示节点向量趋于一致。
- **边端点相似度**：计算相连节点的平均余弦相似度。数值趋近 1，表示相连节点的方向趋于一致。

每个指标记录计算公式、节点集合和边集合。不同深度使用相同统计方式。若增加 NDE，还需记录邻接归一化和能量归一化定义。

建议字段：

| 字段 | 含义 |
|---|---|
| `depth` | GCN 层数 |
| `layer` | 表示所在层 |
| `train_seed` | 训练种子 |
| `best_epoch` | 最佳验证轮次 |
| `val_accuracy` / `val_macro_f1` | 验证表现 |
| `representation_spread` | 表示离散程度 |
| `edge_cosine_similarity` | 边端点平均余弦相似度 |

结果写入 `results/oversmoothing/`，包括逐轮历史、表示统计和深度—指标图。

### SGC 对照

SGC 使用固定传播 `X^(K) = P^K X`，再训练分类器。它作为重复传播的对照，与逐层学习的深层 GCN 分开记录。传播次数、特征归一化方式和分类器配置写入配置快照。

## 异配实验

### 目标

改变 Cora 的边连接方式，观察边同质性变化后 GCN 相对 MLP 的收益。公开划分和节点特征保持不变，图结构是主要变量。

边同质性定义为：

```text
h = (1 / |E|) * sum_(i,j in E) 1(y_i = y_j)
```

### 度守恒重连

采用不使用标签的度守恒双边交换，在无向简单图上实现：

1. 将边整理为无重复的 `u < v` 形式，去除自环。
2. 随机选择两条边 `(a,b)` 和 `(c,d)`，尝试替换为 `(a,d)` 和 `(c,b)`。
3. 新边产生自环或重复边时放弃本次交换。
4. 交换前后检查每个节点的度序列一致。
5. 转回 COO 时同时生成两个方向的存储边。

重连函数只接收 `edge_index` 和随机种子，不接收节点标签。标签仅用于生成后的边同质性统计。

重连强度定义为成功交换次数与原无向边数之比。起始设置为 `0、0.25、0.50、1.00`，其中 0 对应原始图。实际同质性由生成后的图计算，不预设它随交换比例单调变化。

每个重连图使用相同公开 mask 和特征训练 GCN，MLP 使用原基线结果作为同种子参照。

每次生成图后记录：

| 字段 | 含义 |
|---|---|
| `rewire_ratio` | 成功交换次数与原无向边数之比 |
| `rewire_seed` | 重连种子 |
| `edge_homophily` | 生成图的边同质性 |
| `num_edges` | 存储边数量 |
| `degree_check` | 度序列检查结果 |
| `connectivity` | 连通分量等图统计 |
| `val_accuracy` / `val_macro_f1` | 验证表现 |
| `test_accuracy` / `test_macro_f1` | 最终评估表现 |

结果写入 `results/heterophily/`，图结构收益与原始 Cora 基线使用同一指标比较。

## 随机扰动实验

### 目标

在干净 Cora 上训练模型，冻结最佳模型后对输入施加随机扰动，测量 Accuracy、Macro-F1 及其相对干净输入的变化。

模型训练与扰动评估分开。评估直接加载基线检查点，不在扰动输入上重新训练。

### 扰动类型

| 类型 | 实现方式 | 记录字段 |
|---|---|---|
| 随机删边 | 按固定比例抽取现有边并删除 | `edge_drop_rate` |
| 随机加边 | 从不存在的节点对中抽取固定数量的新边 | `edge_add_rate` |
| 特征遮蔽 | 以固定概率将输入特征元素置零 | `feature_mask_rate` |

图扰动以无向边对为单位，删边或加边后同步更新两个方向。加边排除自环和已有边。扰动函数接收随机种子，在 `x` 或 `edge_index` 的副本上操作。

特征遮蔽作用于整张输入图，使用 `new_x = x * mask` 实现。评估仍在 `test_mask` 节点上计算指标。

### 比例与种子

起始比例为 `0、0.05、0.10、0.20`，其中 0 为干净输入。调试使用 `train_seed=1`、`perturb_seed=1001`；正式评估使用模型种子 1—10 和固定扰动种子 1001—1003。

每条结果同时记录两种种子、模型名称、扰动类型、比例和干净输入指标。干净与扰动结果按相同模型种子配对。

### 一致性检查

- 冻结后，所有参数的 `requires_grad` 均为 `False`。
- 扰动前后原始 `data.x` 和 `data.edge_index` 内容不变。
- MLP 在纯删边或加边前后输出一致。
- 加边后的图没有新增自环或重复边。
- 每个配置都有对应的干净输入指标和配对差值。

结果写入 `results/robustness/`，汇总图展示扰动比例与指标变化。
