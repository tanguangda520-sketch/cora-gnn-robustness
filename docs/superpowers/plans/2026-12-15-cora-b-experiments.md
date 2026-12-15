# Cora GNN 第 6、7 章加速实施计划

> P0 至 P5 均已执行。章节与交付包说明见 [给 A 的交接说明](../../b_handoff.md)。

**目标**　在固定 Cora 公开划分下，研究传播深度和重连条件如何改变图结构收益。交付实验、图表及给 A 整合的中文章节稿。
**架构**　从最新 main 创建 b/oversmoothing。B 复用公共数据、训练、表示提取、评估和结果接口。新增通用行为先与 A 对齐输入输出及调用位置。
**环境**　Python 3.12、CPU、仓库 requirements.txt。绘图阶段再配置 Matplotlib。
**依据**　交接说明 v1.0 第 4–7、9–11 节，仓库 docs/api.md、docs/experiments.md 和 docs/results.md。以 main 代码和目录约定为准。

## 共同约束

- 训练种子 1–10，原始公开 mask 和特征。继承 configs/baseline.json，只在深度实验改变层数。验证 Macro-F1 为主，Accuracy 破平，再取最早轮。调试阶段不评估新配置的测试集。
- 复用两层 GCN、MLP 原始历史和最佳权重。新运行保存配置、种子、指纹、历史和最佳权重，源数据及批量输出不提交。仅本地分支，不推送或合并。
- 总体目标 6–10 小时，按实测速度调整。计划时间只计算实际执行时段。

## 复核重点

1. 路径、种子与权重对应，保留 Git 字节指纹。
2. 逐轮复现与固定权重推理分开判定。浮点误差越界时保留原值与差异。
3. 隐藏层与输出层分别分析，显式标记零向量。
4. 重连不接收标签，保留原图与逐节点度数，按实际成功次数计量。
5. 重连图与模型种子分开统计，避免重复计算原图。

### Task 1 — P0 环境与基线（0–1 h）

- [x] 独立 .venv 安装 requirements.txt，将 v0.1.0 的 20 个 best.pt 补齐到 results/cora_baseline_v1，核对文件与六个源码指纹。
- [x] 运行 python -m unittest discover -s tests -v、python -m experiments.a03_check_public_api 和 python -m experiments.a05_verify_baselines。区分原有 8 项测试、三轮冒烟检查及种子 1 的训练复现。
- [x] tests/test_b_baseline.py 验证指标越界、非有限值和缺失记录会被发现。experiments/b01_verify_baseline.py 用 load_cora、load_best_model 和 evaluate 重新推理两种模型的全部验证、测试指标，输出逐项差值。使用绝对容差 1e-7，记录跨平台偏差。
- [x] 交付 P0 核验报告及复核命令。原始参考结果保持不变。

核验已执行，严格容差存在差异，详见 [P0 报告](../../b_p0_audit.md)。

### Task 2 — P1 深度实验（1–2 h）

- [x] 在 src/analysis/representation.py 实现全节点离散度、归一化离散度和非零端点平均余弦。用常量、缩放和零向量测试。输入为第 0 层，最后一个 64 维隐藏层用于跨深度比较，logits 单列。
- [x] experiments/b02_oversmoothing.py 用 RunConfig、train_model 和 get_representations 验证 2/4/8 层形状、历史及 seed 1 的验证结果。锁定后新增 20 次训练。

### Task 3 — P2 两个机制对照（2–3 h）

- [x] experiments/b03_propagation.py 固定对称归一化带自环的 P，计算 P^K X，K 取 0、1、2、4、8、16、32、64。验证 K=0 恒等，不训练分类器。
- [x] src/analysis/rewiring.py 实现无标签双边交换，两种交叉方式等概率。交换 0、1320、2639、5278 次，检查每节点度、边数、唯一性、双向性和原图不变性。记录连通性、原边保留率及指纹。

### Task 4 — P3 训练和审计（3–6 h）

- [x] 先测 1/2/4 进程，每进程初始 2 线程。独立种子目录，检查配置与结果完整性后断点续跑，仅重试失败任务。
- [x] experiments/b04_heterophily.py 使用 1001–1003 三条重连序列，每条取 3 个非零强度。替换 data.clone() 的边后调用原训练器重训两层 GCN，新增 90 次。合计 110 次。
- [x] 锁定后计算原始同质性 h、校正同质性 (h−Σq²)/(1−Σq²)，q 为各类边端点占比。记录同训练种子下 GCN−MLP 和重连−原图差值。先在图内和图间分别汇总，再按训练种子配对。

P3 完成 90 次训练、逐权重复算和配对检查，详见 [P3 报告](../../b_p3_audit.md)。

### Task 5 — P4 统计绘图（6–8 h）

- [x] experiments/b05_analyze_results.py 从 results/oversmoothing 和 results/heterophily 重绘 PNG、PDF。拒绝重复或缺失记录。
- [x] 第 6 章输出性能、训练曲线、逐层离散度、余弦、固定传播五图及汇总表。第 7 章输出交换示意、同质性、分类表现、收益散点、结构统计五图及汇总表。

图号、统计口径和本地交付包见 [P4 图表索引](../../b_p4_figures.md)。

### Task 6 — P5 报告交接（8–10 h）

- [x] docs/b_chapters_6_7.md 串联性能、表示与训练证据，区分优化困难、过拟合和过平滑。重连后按实际同质性描述，不预设异配或因果关系。
- [x] 检查全部数字、图表及测试，整理给 A 的复现步骤、字段说明、局限性和答辩问答。保留本地结果和分支。
