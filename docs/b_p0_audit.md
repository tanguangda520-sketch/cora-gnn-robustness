# P0 · Cora 基线复核报告

2026-12-15 · B 组 · 仅复核已发布基线

**结论**　原表中的分类结论可以复现。在固定的 Cora public split 上，GCN 比 MLP 平均提高 23.38 个准确率百分点，Macro-F1 配对增益为 0.2402。原审计要求的绝对误差上限为 1e−7，本机未完全通过。以下保留原判据，单列推理和重新训练的误差。

## 环境与数据

- [main 基准提交](https://github.com/tanguangda520-sketch/cora-gnn-robustness/commit/d7bde370ebf178c074471a5ac8347fa0411c4466) 与 [v0.1.0](https://github.com/tanguangda520-sketch/cora-gnn-robustness/releases/tag/v0.1.0) 一致。交接书记录的 025ededd 属于另一段历史。六份核心源码与配置的字节指纹全部匹配运行记录，原始记录将训练时版本标为 working-tree-no-commit。
- Windows x64，i9-14900HX，CPU 双线程。本地 Python 3.12.14，参考记录为 3.12.15。项目独立环境中 NumPy 2.5.4、SciPy 1.18.1、PyTorch 2.14.1+cpu、PyG 2.8.1，pip check 通过。
- 发布包 SHA-256 为 `9c5f48dec1f856a74a86dc59508d2ddee7ecd826baaa7a424f00dd20429e2889`。20 个权重与发布清单逐项匹配，每个模型 92,231 个参数。
- 8 个 [Planetoid 原始文件](https://github.com/kimiyoung/planetoid/tree/master/data) 的 Git blob 哈希已核对。公共加载器得到 2,708 个节点、1,433 维特征、7 类、10,556 条有向存储边。训练、验证、测试、未使用标签的节点数依次为 140、500、1,000、1,068。

## 固定检查点推理

用 A 的 load_best_model 冻结权重，evaluate 分别评估验证和测试节点。测试结果不参与调参。按训练种子 1–10 配对，表中为均值 ± 样本标准差。下表从本机推理明细重算，保留六位小数与发布值一致。

|模型|验证 Accuracy|验证 Macro-F1|测试 Accuracy|测试 Macro-F1|
|---|---|---|---|---|
|MLP|0.595000 ± 0.012552|0.587477 ± 0.012142|0.572300 ± 0.014863|0.557758 ± 0.013768|
|GCN|0.790200 ± 0.009065|0.779537 ± 0.008655|0.806100 ± 0.007608|0.797943 ± 0.008435|
|同种子 GCN − MLP|0.195200 ± 0.018456|0.192061 ± 0.017521|0.233800 ± 0.016123|0.240185 ± 0.016302|

20 个模型 × 2 个划分 × 3 项指标，111/120 项在原容差内。验证集超限 8 项，测试集超限 1 项。

|指标|通过|最大绝对差|超限位置|
|---|---:|---:|---|
|Accuracy|40/40|0|无|
|Macro-F1|38/40|1.1921e−7|GCN 种子 1 测试、10 验证|
|loss|33/40|2.3842e−7|MLP 种子 6–10 验证、GCN 种子 2 和 5 验证|

公共 a05 在 MLP 种子 6 的验证损失处停止，实测 1.3001295328140259，参考 1.3001294136047363。该脚本的测试部分仅核对保存记录，因此另用 b01 完成全部推理和下述种子 1 重训。

## 历史复核与种子 1 重训

原 20 份历史共 1,536 轮。按验证 Macro-F1、Accuracy、最早轮次重选，最佳和停止轮次全部一致。使用公共 train_model 重新训练种子 1，仅使用训练与验证集，未覆盖发布权重。

|模型|最佳轮 / 停止轮（两端一致）|验证准确率完全相同|训练 loss 超限|验证 loss 超限|验证 Macro-F1 超限|
|---|---|---|---:|---:|---:|
|MLP|53 / 103|103/103|0|45|2|
|GCN|5 / 55|55/55|2|10|3|

逐轮最大绝对差 3.5763e−7，出现在 MLP 验证损失。固定检查点在 1、2、4、8 个线程下分别通过 110、111、111、111 项。切换通用 CPU 运算路径后，双线程通过 112 项。结果符合浮点舍入对运算顺序敏感的特征，尚不能确定全部差异的单一来源。未取得参考逐节点预测，不能据此断言每个节点的预测相同。

**给 A 的建议**　保留原始核验结果。后续如要增加跨平台容差档，先由 A 统一约定浮点指标的比较方式，另保留精确的轮次、划分与分类结果检查。B 未修改公共代码和容差。

## 本机复跑

在仓库根目录执行下列 PowerShell 命令。新克隆时用 `git clone -c core.autocrlf=false` 保留原始换行，按 requirements.txt 建立 Python 3.12 虚拟环境，把发布包的 results 子树合入仓库对应路径。

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -m pip check
& $python -X utf8 -m unittest discover -s tests -v
& $python -X utf8 -m experiments.a03_check_public_api
& $python -X utf8 -m experiments.a05_verify_baselines
& $python -X utf8 -m experiments.b01_verify_baseline --replay
```

原有 8 项和新增 3 项测试全部通过。a03 三轮接口检查通过。当前机器上最后两条严格审计命令均返回非零状态。依赖导入时有 torch.jit.script 弃用提示。b01 始终以原阈值判定，省略 --replay 可仅复查静态权重。当前运行的逐项差值、重训历史、环境与权重摘要、命令日志位于本地 `artifacts/p0/`。再次运行会更新该目录中的同名核验输出，参考数据保持原样。
