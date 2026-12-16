# Cora 深度、固定传播与重连实验复现指南

只想核对论文数字，可以直接查看[正文与十张图](b_chapters_6_7.md)、[深度汇总表](../results/T6_depth.csv)和[重连汇总表](../results/T7_rewiring.csv)。两张 CSV 保留完整精度，图表中的数字按显示位数取整。

|目的|需要的材料|是否训练|
|---|---|---|
|核对已发表格和图|仓库内的正文、PNG 和 CSV|否|
|从记录重绘|完整的深度、固定传播和重连记录，以及仓库中的基线记录|否|
|复核发布基线|Cora 数据和 20 个基线检查点|默认只推理|
|从头生成两章数据|Cora 数据、基线记录和 20 个检查点|20 次深度训练、90 次重连训练，另有短验证|

## 环境与配置

从仓库根目录运行命令。使用 Python 3.12 和 CPU。Windows 新克隆时可用 `git clone -c core.autocrlf=false` 保留仓库换行符，源码和结果文件采用字节级指纹校验。首次加载会将 Cora 缓存在 `data/Planetoid/Cora`。绘图还需要微软雅黑、Noto Sans CJK SC 等中文字体。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $py -m pip install -r requirements.txt -r B/requirements.txt
& $py -m pip check
& $py -m unittest discover -s B/tests -t . -v
```

在 Linux 或 macOS 上可激活 Python 3.12 虚拟环境，设置同名环境变量，将下文的 `& $py` 替换为 `python`。

- [基线配置](../../configs/baseline.json)使用 Planetoid 公开划分，训练、验证和测试集分别有 140、500、1,000 个节点。训练种子为 1–10，隐藏维度 64，Dropout 0.5，学习率 0.01，权重衰减 0.0005，最多 200 轮，早停耐心为 50 轮。先比较验证 Macro-F1，再比较验证准确率，仍相同时取最早轮。
- [深度与传播配置](../configs/b_oversmoothing.json)指定 2、4、8 层 GCN 和 8 个传播步数。每个进程使用两个 CPU 线程。
- [重连配置](../configs/b_heterophily.json)指定图种子 1001–1003，每条交换链在 1,320、2,639、5,278 次成功交换后取样。原图只计一次。

## 基线复核与跨平台浮点差异

从 [v0.1.0 Release](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/tag/v0.1.0) 下载[基线权重](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/download/v0.1.0/cora_baseline_v1_checkpoints.zip)和 [SHA-256 校验文件](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/download/v0.1.0/cora_baseline_v1_checkpoints.sha256)。校验压缩包后按包内相对路径补齐 `results/cora_baseline_v1/{mlp,gcn}/seed_01` 至 `seed_10` 下的 `best.pt`，保留仓库原有的配置、历史和汇总文件。

```powershell
& $py -m B.experiments.b01_verify_baseline
```

默认只加载固定权重并复算验证和测试指标。加上 `--replay` 会额外重训两种模型的种子 1。核验明细写入 `B/artifacts/baseline/inference.csv` 和 `audit.json`。

参考运行使用 Python 3.12.15，Windows 复核环境使用 3.12.14。固定权重的 120 项指标中，111 项满足绝对误差不超过 `1e-7`，40 项准确率全部一致。Macro-F1 和损失的最大绝对差分别为 `1.1921e-7` 和 `2.3842e-7`。严格核验出现超限时命令会返回非零。请先核对源码、权重、数据划分和最佳轮次，再逐项检查偏差。不能把任意失败都归为舍入误差。本文采用发布值，详见[基线复核](baseline.md)。

## 深度实验

先用种子 1 检查表示形状和验证指标，再按相同协议运行正式矩阵。`--workers` 可取 1、2 或 4。两层模型复用发布权重和历史，四层与八层各训练 10 次。

```powershell
& $py -m B.experiments.oversmoothing.b02_oversmoothing --smoke
& $py -m B.experiments.oversmoothing.b02_oversmoothing --formal --workers 4
```

输出位于 `B/results/oversmoothing/`。核对 30 组记录和 170 条表示统计。比较不同深度时使用最后一个隐藏层，输入和分类输出单列，详见[深度实验](depth.md)。

## 固定传播

```powershell
& $py -m B.experiments.oversmoothing.b03_propagation
```

在原图上加自环，使用对称归一化传播矩阵，记录 K 为 0、1、2、4、8、16、32、64 时的表示。K 为 0 时应与原始特征相同。该命令不训练分类器，会更新 `B/results/oversmoothing/propagation/` 中的同名文件。

## 重连实验

```powershell
& $py -m B.experiments.heterophily.b04_prepare_graphs
& $py -m B.experiments.heterophily.b04_heterophily --validate
& $py -m B.experiments.heterophily.b04_heterophily --formal --workers 4
& $py -m B.experiments.heterophily.b04_audit
```

按顺序生成图、验证图和训练配置、在 9 张重连图上各训练 10 次，最后重载 90 个最佳权重并核对指标。构图只读边和节点数，不读取标签。检查每个节点度数、边数、自环、重复边及连通分量，见[固定传播与重连图构造](propagation_and_rewiring.md)。重连同时改变邻居和连通性，不能把结果单独归因于同质性。

## 从完整记录重绘和核对正文

公开仓库中的两张汇总表不足以重绘训练曲线。需要以下两个完整目录以及根目录的基线记录。若已有采用旧目录布局的记录，在独立副本中将 `results/oversmoothing/` 和 `results/heterophily/` 分别复制到 `B/results/` 下，保留原始内容。仅重绘时可跳过数据下载、权重下载和以上实验命令。

```powershell
& $py -m B.experiments.b05_analyze_results
& $py -m B.experiments.b06_verify_report
```

第一条命令校验逐轮记录和统计表，输出 `B/artifacts/plots/Cora_figures.zip` 和 `B/artifacts/plots/figures/`。第二条核对正文的 7 行表格、图序、训练历史及导出清单。跨平台渲染受字体和绘图库版本影响，优先比较 `figures/tables/` 下的两张 CSV。图表解释见[统计口径](figures.md)。

## 结果目录和字段

以下路径相对于 `B/results/`。逐次训练和权重目录由实验生成。

|文件或目录|核对方法|
|---|---|
|`oversmoothing/depth_*/seed_*/`|按深度和种子定位。`run.json` 记录最佳轮、停止轮、验证与测试指标，`history.csv` 记录逐轮损失与验证指标。新记录中的 `checkpoint_file` 相对于对应的 `run.json`。|
|`oversmoothing/runs.csv`、`layers.csv`|用 `depth` 和 `train_seed` 配对，`layer` 和 `kind` 区分表示。比较 `representation_spread`、`normalized_spread`、`edge_cosine_similarity` 三项。|
|`oversmoothing/propagation/metrics.csv`|按 `k` 查询固定传播的 8 组表示指标。|
|`heterophily/graphs/`、`heterophily/runs/`|用 `graph_stats.csv` 找到边数组。用图种子、成功交换次数和训练种子定位单次运行目录。|
|`heterophily/runs.csv`|原图 10 行，重连 90 行。`target_ratio` 是目标档位，`rewire_ratio` 是成功交换次数除以 5,278。`rewire_seed` 和 `perturb_seed` 指同一图种子，原图留空。|
|`heterophily/graph_summary.csv`、`paired_by_seed.csv`、`summary.csv`|分别按图、按档位与训练种子、按档位汇总。图间与训练种子间的样本标准差分开报告，详见[重连实验](rewiring.md)。|

`gain_test_accuracy` 为 GCN 减同种子的 MLP，`delta_test_accuracy` 为当前图 GCN 减同种子原图 GCN。差值乘 100 得百分点，带 `_pp` 后缀的列已经换算。

## 历史记录与续跑

正式命令校验已存在的运行，跳过匹配项。源码、配置或数据指纹改变时请在独立目录中重新实验。原深度和重连训练源码分别对应提交 `0ec2cc5`、`fb54364`。历史记录缺少 `code_version`，原深度实验也未单独记录标签指纹。现版本校验标签和源码路径，旧记录可用于重绘，不能与新协议混合续跑。复查历史权重时使用对应版本和原目录布局。
