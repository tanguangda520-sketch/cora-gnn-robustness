# Cora 第 6、7 章交接说明

## 在 GitHub 上阅读或从头训练

仓库中的 docs/b_chapters_6_7.md 已嵌入十张图，docs/b_results 下有两张完整精度汇总表。逐次实验目录、数据缓存、权重和三个压缩包均在本地另存。只有下文的复现包包含直接重绘所需的运行记录。

首次从仓库复现，使用 `git clone -c core.autocrlf=false` 保留受指纹保护的源码和 CSV 字节。先按下文安装两份依赖并设置环境变量，跳过“仅重绘”的最后一条绘图命令。从 v0.1.0 发布包补齐 20 个基线权重，再按“重训或复查权重”从公共测试开始执行。除公共测试与调试外，正式训练共 110 次。完成后才可运行绘图和打包脚本。

## 给 A 的整合建议

主线是“图结构在什么条件下帮助节点分类”。第 6 章先固定边、改变深度。第 7 章回到两层，固定度数、改变邻居。下一章可转向干净图训练后冻结权重的测试时扰动。第 7 章在每张新图上重新训练，不能与冻结模型的抗扰动表现混为一谈。

- **正文包 Cora_B_report.zip**　优先复制 Word 中的两章正文和两张可编辑表，PDF 供校对。Markdown 版与 figures 目录保持同级即可显示图。独立图在 figures/png 与 figures/pdf，完整精度表在 figures/tables。参考文献编号 [1] 至 [3] 在合并全文时按总文献表调整。答辩稿见 defense.md。
- **复现包 Cora_B_reproduce.zip**　独立解压到空目录，包含公共代码快照、B 的脚本与配置、测试、审计说明、去权重的运行记录和 10 张图的边数组。请勿整体覆盖团队仓库。B 的改动以个人分支为准，公共接口和基线未改。复现包不包含虚拟环境、Cora 原始数据、权重或 Git 历史。
- **权重包 Cora_B_weights.zip**　单独保留 20 个发布权重及本次新增的 110 个权重。需要重新推理时才合入复现包相应的 results 子目录。各包的 SHA256SUMS.txt 分别对应本包，提取权重时只复制 results。
- 只放两张图时，可选图 6-4 和图 7-4。若要量化性能下降，补图 6-1。图 6-4 的逐层上升只覆盖第一个到第七个隐藏层。图 7-4 的数字单位为百分点。

## 仅重绘，不需要数据下载或权重

在复现包根目录使用 Python 3.12、CPU 和可用的中文字体。绘图只读取结果文件，会导入 PyTorch 和 PyG。Windows 本机使用微软雅黑。以下 PowerShell 命令在已有相应环境时可跳过安装部分。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt -r requirements-p4.txt
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $py -m pip check
& $py -m experiments.b05_analyze_results
```

输出为 artifacts/p4/Cora_P4.zip 与 artifacts/p4/figures。独立 PDF 各 1 页，汇编 PDF 共 12 页。输出清单记录输入与图表指纹。字体、平台和渲染库变化可能改变图像字节，先对比两张 CSV。

## 重训或复查权重

在复现包的另一份副本操作。首次运行公共测试或加载器时需能访问 Cora 数据源，或沿用本机 data/Planetoid 缓存。先补齐 results/cora_baseline_v1 的 20 个 best.pt，也可从 [v0.1.0](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/tag/v0.1.0) 获取。原始基线保留。若要从头训练，请先把 results/oversmoothing 和 results/heterophily 两个目录整体另存到结果目录之外。只复核已有模型时保留这两个目录，补齐所有权重，保持源码字节和运行环境一致。

```powershell
& $py -m unittest discover -s tests -v
& $py -m experiments.b02_oversmoothing --smoke
& $py -m experiments.b02_oversmoothing --formal --workers 4
& $py -m experiments.b03_propagation
& $py -m experiments.b04_prepare_graphs
& $py -m experiments.b04_heterophily --validate
& $py -m experiments.b04_heterophily --formal --workers 4
& $py -m experiments.b04_audit
& $py -m experiments.b05_analyze_results
```

已有目录通过校验时正式命令跳过训练。P1 续跑检查文件与权重指纹，P3 审计会重载 90 个重连权重并复算六项指标。图表适用于本次锁定实验，换数据或改配置后必须重新审阅结论。

**历史结果与新协议分开使用。** 原 P1 和 P3 的 run.json 均未写 code_version，原 P1 输入指纹未单独包含标签。P1 和 P3 训练代码分别对应 0ec2cc5 和 fb54364。复核 2026-12-15 的原始权重时，使用当日的复现包源码或提交 0745136，并保留原始运行记录与配置。自 26b5274 起，两个训练入口都记录代码版本并校验标签。新版可直接从旧记录重绘，正式训练和权重审计仍严格检查源码指纹，新旧训练目录不能混用。

本机 Python 3.12.14 与发布环境 3.12.15 略有区别。P0 固定推理在 1e−7 容差下 111/120 项通过，准确率一致，保留发布值。A 的严格复现命令和 B 的基线重放在本机可能返回非零，详见 docs/b_p0_audit.md。P3 的 540 项重推理与本机记录完全一致。避免把两项结果合并表述为“所有基线均逐位复现”。

## 文件与统计口径

|位置或字段|含义|
|---|---|
|results/oversmoothing/runs.csv、layers.csv|30 组深度记录、170 条表示记录。depth 与 train_seed 确定运行，layer 和 kind 区分输入、隐藏层和输出。|
|results/oversmoothing/propagation/metrics.csv|8 档固定传播，未训练分类器。|
|results/heterophily/runs.csv|原图 10 行和重连 90 行。按 rewire_seed、successful_swaps、train_seed 定位，原图图种子为空。|
|rewire_ratio、target_ratio、perturb_seed|实际交换强度、目标档位和重连种子。perturb_seed 与 rewire_seed 相同。|
|gain_test_accuracy、delta_test_accuracy|同训练种子 GCN 减 MLP、当前图 GCN 减原图 GCN。数值乘 100 得百分点，表 6 中带 _pp 的字段已换算。|
|graph_summary.csv、paired_by_seed.csv、summary.csv|每图一行、每档每训练种子一行、每档一行。图间标准差与训练种子标准差均为样本标准差，不代表置信区间。|

`python -m experiments.b06_handoff` 在完成 P4 后校验表格和图位，生成正文与复现压缩包。若 artifacts/p5/final 中已有同名 Word 和 PDF，会一并收录。该命令不更新 Word、PDF 正文和权重包，修改正文后需同步校对这些文件。
