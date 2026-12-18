"""Matplotlib drawing routines for the Chinese Cora figure set."""
from statistics import mean, stdev

import numpy as np

PAGES = ("6-1_performance", "6-2_training", "6-3_dispersion", "6-4_cosine",
         "6-5_propagation", "T6_depth", "7-1_swap", "7-2_homophily",
         "7-3_performance", "7-4_gain", "7-5_structure", "T7_rewiring")
INK, SUB, GRID = "#142D46", "#496179", "#D6E0E9"
BLUE, TEAL, RUST, GOLD = "#275BA4", "#007C78", "#BD4C26", "#9D6616"
COLORS = [BLUE, TEAL, RUST]
MARKS = ["o", "s", "^"]
DEPTHS = (2, 4, 8)
INTENSITY = ["0", "0.25", "0.50", "1.00"]
X = [0, .25, .5, 1.]


def configure():
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    options = (
        "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
        "PingFang SC", "PingFang HK", "Arial Unicode MS", "Hiragino Sans GB", "SimHei",
    )
    font = next((x for x in options if x in fonts), None)
    if font is None:
        raise RuntimeError("Install a Chinese font, for example Noto Sans CJK SC")
    mpl.rcParams.update({
        "font.family": font, "pdf.fonttype": 42, "font.size": 11,
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": GRID, "axes.labelcolor": SUB,
        "text.color": INK, "xtick.color": SUB, "ytick.color": SUB, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 7,
        "ytick.major.pad": 6, "axes.labelpad": 9, "legend.frameon": False,
        "lines.linewidth": 2, "grid.color": GRID, "grid.linewidth": .65,
    })
    return font


def page(key, title, note):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(10, 6), facecolor="white")
    chapter = 6 if "6" in key else 7
    color, section = (BLUE, "传播深度与过平滑") if chapter == 6 else (TEAL, "度守恒重连与同质性")
    prefix = "表 "+key[1:]+"-1" if key.startswith("T") else "图 "+key
    fig.text(.055, .91, prefix+"    /    "+section, color=color, fontsize=11, weight="bold")
    fig.text(.945, .91, "CORA     /     PUBLIC SPLIT", ha="right", fontsize=9, color=SUB)
    fig.text(.055, .815, title, fontsize=19, weight="bold")
    fig.add_artist(Line2D([.055, .945], [.105, .105], color=GRID, lw=.8, transform=fig.transFigure))
    fig.text(.055, .045, note, fontsize=9.8, color=SUB)
    return fig


def panel(fig, rect, title):
    ax = fig.add_axes(rect)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y")
    return ax


def two(fig, titles, height=.46):
    return [panel(fig, [x, .225, .365, height], t) for x, t in zip((.095, .575), titles)]


def series(ax, x, y, i, **kw):
    if i == 0:
        ax.plot(x, y, color=BLUE, marker="o", ms=12, mfc="none", mew=1.7, zorder=4, **kw)
    else:
        ax.plot(x, y, color=COLORS[i], marker=MARKS[i], ms=7, mec="white", mew=.9, **kw)


def depth_legend(fig, axes):
    handles, labels = axes.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(.955, .771),
               ncol=3, fontsize=10, columnspacing=1.5)


def depth_performance(runs, summary):
    fig = page("6-1", "八层 GCN 的测试准确率在十组配对中均低于两层",
               "细线连接同一训练种子。大点和误差线表示 10 个种子的均值与样本标准差。")
    for ax, field, scale, fmt in zip(two(fig, ["A   测试准确率（%）", "B   测试 Macro-F1"]),
                                    ("test_accuracy", "test_macro_f1"), (100, 1), (".2f", ".4f")):
        values = np.array([[runs[d, s][field] for d in DEPTHS] for s in range(1, 11)])*scale
        ax.plot(range(3), values.T, "-o", lw=1, ms=3.5, color="#ABBECE", alpha=.75)
        for i, row in enumerate(summary):
            m, sd = row[field+"_mean"]*scale, row[field+"_sd"]*scale
            ax.errorbar(i, m, yerr=sd, fmt=MARKS[i], ms=9, mec="white", capsize=5,
                        elinewidth=2.2, color=COLORS[i], zorder=5)
            ax.text(i, .93, format(m, fmt), ha="center", transform=ax.get_xaxis_transform(),
                    color=COLORS[i], weight="bold", fontsize=11)
        ax.set_xticks(range(3), ["2 层", "4 层", "8 层"])
        ax.set(xlim=(-.38, 2.38), ylim=(.68*scale, .86*scale))
    return fig


def training(histories, runs):
    fig = page("6-2", "八层模型的最佳轮次分布更分散",
               "每条线对应一个训练种子，止于实际停止轮。圆点标出验证集选中的最佳轮。训练损失取参数更新前的值。")
    for i, d in enumerate(DEPTHS):
        for j, k in enumerate(("train_loss", "val_macro_f1")):
            ax = fig.add_axes([.115+i*.293, .47-j*.285, .245, .212])
            ax.grid(axis="y")
            if not j:
                ax.set_title(f"{d} 层 GCN", color=COLORS[i], weight="bold", pad=10)
            for s in range(1, 11):
                hist = histories[d, s]
                y = [r[k] for r in hist]
                ax.plot(range(1, len(y)+1), y, color=COLORS[i], lw=.85, alpha=.55)
                if j:
                    t = int(runs[d, s]["best_epoch"])
                    ax.scatter(t, y[t-1], color=COLORS[i], s=19, edgecolors="white", lw=.55, zorder=3)
            ax.set_xlim(0, 202)
            ax.set_xticks([0, 50, 100, 150, 200])
            if j:
                ax.set(ylim=(0, .9), yticks=[0, .4, .8])
                ax.set_xlabel("训练轮次", labelpad=3)
            else:
                ax.set(ylim=(0, 2.5), yticks=[0, 1, 2])
                ax.tick_params(labelbottom=False)
            if i == 0:
                ax.set_ylabel("验证 Macro-F1" if j else "训练损失")
            else:
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=9)
    return fig


def dispersion(layers, profile):
    fig = page("6-3", "八层模型的末隐藏层仍保留较高的全图离散度",
               "仅比较 64 维隐藏层。各点为 10 个种子的均值。归一化离散度为中心化平方和占总平方和的比例。")
    a, b = two(fig, ["A   原始离散度（对数轴）", "B   归一化离散度"], .43)
    for ax, key in zip((a, b), ("representation_spread", "normalized_spread")):
        for i, d in enumerate(DEPTHS):
            series(ax, range(1, d), profile(layers, d, key), i, label=f"{d} 层")
        ax.set(xticks=range(1, 8), xlabel="隐藏层序号", xlim=(.65, 7.35))
    a.set_yscale("log")
    a.set_yticks([2, 5, 10, 20, 50, 100, 200, 500], ["2", "5", "10", "20", "50", "100", "200", "500"])
    a.minorticks_off()
    b.set(ylim=(.2, .84))
    depth_legend(fig, b)
    return fig


def cosine(layers, profile):
    fig = page("6-4", "八层模型的隐藏层边余弦逐层上升，末隐藏层仍低于四层",
               "64 维隐藏层与 7 维输出分开统计。各点为 10 个种子的均值。所有端点向量均非零，每次计入 5,278 条无向边。")
    a = panel(fig, [.105, .225, .49, .43], "A   隐藏层的平均边余弦")
    b = panel(fig, [.72, .225, .22, .43], "B   输出层的平均边余弦")
    for i, d in enumerate(DEPTHS):
        key = "edge_cosine_similarity"
        series(a, range(1, d), profile(layers, d, key), i, label=f"{d} 层")
        y = [layers[d, s, d][key] for s in range(1, 11)]
        b.errorbar(i, mean(y), yerr=stdev(y), color=COLORS[i], fmt=MARKS[i], capsize=4, ms=7)
    a.set(xticks=range(1, 8), xlabel="隐藏层序号")
    b.set_xticks(range(3), ["2 层", "4 层", "8 层"])
    b.set(xlim=(-.45, 2.45), xlabel="误差线为样本标准差")
    for ax in (a, b):
        ax.set(ylim=(.86, 1.005), yticks=np.arange(.86, 1.01, .02))
    depth_legend(fig, a)
    return fig


def propagation(fixed):
    fig = page("6-5", "固定传播使邻居表示趋同，全图离散度仍高于零",
               "使用带自环的对称归一化邻接矩阵反复传播原始特征。横轴按观测档位等距排列，未训练分类器。")
    steps = sorted(fixed)
    for ax, key, color in zip(two(fig, ["A   归一化离散度", "B   平均边余弦"]),
                              ("normalized_spread", "edge_cosine_similarity"), (BLUE, TEAL)):
        y = [fixed[k][key] for k in steps]
        ax.plot(range(8), y, "-o", ms=7, mec="white", color=color)
        ax.set_xticks(range(8), [str(k) for k in steps])
        ax.set(ylim=(0, 1.1), xlabel="传播步数 K", xlim=(-.4, 7.4))
        for j in (0, 7):
            ax.annotate(f"{y[j]:.4f}", (j, y[j]), xytext=(0, 10 if not j and y[j]>.8 else -21),
                        textcoords="offset points", color=color, ha="left" if not j else "right", weight="bold")
    return fig


def swap():
    fig = page("7-1", "无标签双边交换如何保持每个节点的度数",
               "示意图仅展示一种交换方式。实际算法等概率选择两种配对，拒绝共享端点、自环和重复边，按成功次数计量。")
    ax = fig.add_axes([.05, .18, .9, .56])
    ax.set(xlim=(0, 10), ylim=(0, 4))
    ax.axis("off")
    for offset, title, links, col, foot in (
        (0, "交换前", [(0, 1), (2, 3)], RUST, "移除 A-B 和 C-D"),
        (6, "交换后", [(0, 2), (1, 3)], TEAL, "加入 A-C 和 B-D")):
        pts = np.array([(1, 2.74), (3, 2.74), (1, 1.15), (3, 1.15)]) + [offset, 0]
        for x, y in pts:
            side = 1 if x > offset+2 else -1
            ax.plot([x, x+.7*side], [y, y], color="#ABBECD", lw=2, marker="o", ms=7)
        for i, j in links:
            ax.plot(*pts[[i, j]].T, color=col, lw=3, ls="--" if not offset else "-")
        ax.scatter(*pts.T, s=840, color="white", edgecolors=INK, lw=1.6, zorder=4)
        for (x, y), letter in zip(pts, "ABCD"):
            ax.text(x, y, letter, color=INK, ha="center", va="center", weight="bold", zorder=5)
        ax.text(2+offset, 3.65, title, weight="bold", ha="center", fontsize=14)
        ax.text(2+offset, .26, foot, ha="center", color=col, weight="bold", fontsize=12)
    ax.annotate("", xy=(5.8, 1.95), xytext=(4.2, 1.95),
                arrowprops=dict(arrowstyle="-|>", color=SUB, lw=1.8, mutation_scale=19))
    ax.text(5, 2.35, "各失一边", ha="center", color=SUB)
    ax.text(5, 1.36, "各增一边", ha="center", color=SUB)
    return fig


def homophily(rows, graphs):
    fig = page("7-2", "重连削弱同质性，最高强度下仍高于随机混合水平",
               "各点为图均值，竖线为图间极差。非零强度各有 3 张图。虚线为按类别边端点比例计算的随机混合参照。")
    for ax, k, null, color in zip(two(fig, ["A   同类端点边占比", "B   校正同质性"]),
                                   ("edge_homophily", "adjusted_homophily"),
                                   (rows[0]["random_mixing_mean"], 0), (BLUE, TEAL)):
        y = [r[k+"_mean"] for r in rows]
        ax.plot(X, y, color=color, lw=1.8)
        ax.axhline(null, color=SUB, ls=(0, (4, 3)), lw=1.2)
        ax.text(-.06, null-.065, f"随机混合  {null:.3f}", color=SUB, fontsize=9)
        for i, val in enumerate(y):
            points = [g[k] for g in graphs.values() if g["target_ratio"] == rows[i]["target_ratio"]]
            ax.errorbar(X[i], val, yerr=[[val-min(points)], [max(points)-val]], color=color, capsize=4, lw=1.2)
            ax.scatter(X[i], val, s=38, facecolor=color, edgecolor="white", lw=.7, zorder=3)
            ax.text(X[i]+(.065 if i in (1, 2) else 0), val+.07, f"{val:.3f}",
                    ha="center", color=color, weight="bold")
        ax.set_xticks(X, INTENSITY)
        ax.set(xlim=(-.11, 1.11), ylim=(-.1, .98), xlabel="目标交换强度")
    return fig


def classification(rows, mlp):
    fig = page("7-3", "交换强度从 0.25 升至 0.50，GCN 表现降至 MLP 以下",
               "实线连接各档 GCN 均值，竖线表示图间样本标准差。原图只计一次。虚线为同一组训练种子的 MLP 均值。")
    for ax, k, scale in zip(two(fig, ["A   测试准确率（%）", "B   测试 Macro-F1"]),
                             ("test_accuracy", "test_macro_f1"), (100, 1)):
        y = [r[k+"_mean"]*scale for r in rows]
        base = mlp[k]*scale
        ax.axhline(base, color=RUST, ls="--", lw=1.5)
        ax.text(-.06, base-.043*scale, f"MLP  {base:.2f}" if scale==100 else f"MLP  {base:.4f}",
                color=RUST, fontsize=10)
        ax.plot(X, y, "-o", ms=7, mec="white", color=TEAL)
        for i, val in enumerate(y):
            if i:
                ax.errorbar(X[i], val, yerr=rows[i][k+"_graph_std"]*scale, capsize=5, color=TEAL, lw=1.6)
            ax.text(X[i]+(.08 if i == 1 else 0), val+(.052 if i != 2 else -.087)*scale,
                    format(val, ".2f" if scale==100 else ".4f"),
                    ha="center", color=TEAL, weight="bold")
        ax.set_xticks(X, INTENSITY)
        ax.set(xlim=(-.12, 1.12), ylim=(.27*scale, .92*scale), xlabel="目标交换强度")
    return fig


def gain(graphs):
    fig = page("7-4", "校正同质性仍为正时，GCN 的结构收益已转负",
               "每点为一张图的 10 个同种子差值均值，数字为各档均值。同一图种子下的各档共享交换序列。")
    ax = panel(fig, [.108, .225, .614, .46], "GCN − MLP 测试准确率（百分点）")
    ax.axhspan(-26, 0, color="#FFF6F0")
    ax.axhline(0, color=INK, lw=1.2)
    for i, ratio in enumerate((0, .25, .5, 1.)):
        group = [g for g in graphs.values() if g["target_ratio"] == ratio]
        x = [g["adjusted_homophily"] for g in group]
        y = [g["gain_test_accuracy_mean"]*100 for g in group]
        ax.scatter(x, y, color=[INK, TEAL, GOLD, RUST][i], s=50, marker="os^D"[i],
                   edgecolor="white", lw=.8, zorder=3, label=INTENSITY[i]+("   原图" if not i else ""))
        ax.annotate(f"{mean(y):+.2f}", (mean(x), mean(y)), xytext=(-15 if not i else 17, -3),
                    textcoords="offset points", ha="right" if not i else "left", weight="bold",
                    color=[INK, TEAL, GOLD, RUST][i])
    ax.legend(title="目标交换强度", bbox_to_anchor=(1.05, .94), loc="upper left", labelspacing=1)
    ax.set(xlim=(0, .85), ylim=(-26, 30), xlabel="校正同质性")
    ax.text(.82, 2.2, "GCN 更高", color=TEAL, ha="right", fontsize=10)
    ax.text(.82, -5, "MLP 更高", color=RUST, ha="right", fontsize=10)
    return fig


def structure(graphs):
    fig = page("7-5", "节点度数保持不变，原边保留率与连通分量数均下降",
               "细线分别连接图种子 1001、1002、1003 的交换序列。大点表示各档均值，三条序列从同一张原图出发。")
    for i, (k, title, scale) in enumerate([
        ("retention", "A   原边保留率（%）", 100), ("components", "B   连通分量数", 1),
        ("largest_fraction", "C   最大分量占比（%）", 100)]):
        ax = panel(fig, [.093+.3*i, .225, .242, .455], title)
        vals = np.array([[graphs[g if c else 0, c][k]*scale for g in (1001, 1002, 1003)]
                         for c in (0, 1320, 2639, 5278)])
        ax.plot(X, vals, "-o", color="#ACBECA", ms=3.7, lw=1.1)
        ax.scatter(X, vals.mean(axis=1), color=COLORS[i], edgecolor="white", s=52, zorder=4)
        ax.set_xticks(X, INTENSITY, fontsize=9)
        ax.set(xlim=(-.09, 1.09), xlabel="目标交换强度", ylim=[(0, 110), (0, 87), (90, 100)][i])
    return fig


def table(chapter, rows):
    if chapter == 6:
        fig = page("T6", "深度实验汇总", "每个模型采用相同的 10 个训练种子。± 表示样本标准差。表示指标取最佳模型的末个 64 维隐藏层。")
        header = ["层数", "参数量", "平均最佳轮", "准确率（%）", "Macro-F1", "归一化离散度", "边余弦"]
        body = [[str(r["depth"]), f'{r["parameters"]:,}', f'{r["best_epoch_mean"]:.1f}',
                 f'{100*r["test_accuracy_mean"]:.2f} ± {100*r["test_accuracy_sd"]:.2f}',
                 f'{r["test_macro_f1_mean"]:.4f} ± {r["test_macro_f1_sd"]:.4f}',
                 f'{r["normalized_spread_mean"]:.4f}', f'{r["edge_cosine_similarity_mean"]:.4f}'] for r in rows]
        widths = [.075, .13, .13, .17, .20, .17, .125]
        note = "Cora 原图上八层相对两层的测试准确率差值（百分点）"
        result = f'{rows[-1]["delta_vs_2_pp"]:+.2f} ± {rows[-1]["delta_sd_pp"]:.2f}'
    else:
        fig = page("T7", "重连实验汇总", "准确率与 Macro-F1 使用测试集。收益为同种子 GCN 减 MLP 的准确率差。原图没有图间标准差。")
        header = ["目标强度", "图数", "同质性", "校正同质性", "准确率（%）", "Macro-F1", "收益（百分点）"]
        body = [[INTENSITY[i], str(r["graph_count"]), f'{r["edge_homophily_mean"]:.4f}',
                 f'{r["adjusted_homophily_mean"]:.4f}', f'{100*r["test_accuracy_mean"]:.2f}',
                 f'{r["test_macro_f1_mean"]:.4f}', f'{100*r["gain_test_accuracy_mean"]:+.2f}']
                for i, r in enumerate(rows)]
        widths = [.13, .08, .13, .155, .17, .145, .19]
        note = "各非零档准确率的图间标准差（百分点，按强度递增）"
        result = "  /  ".join(f'{100*r["test_accuracy_graph_std"]:.2f}' for r in rows[1:])
    ax = fig.add_axes([.055, .31, .89, .41])
    ax.axis("off")
    tab = ax.table(cellText=body, colLabels=header, cellLoc="center", bbox=[0, 0, 1, 1], colWidths=widths)
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.5)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not r else "#EFF4F8" if r%2 else "#F8FAFC")
        if r == 0:
            cell.set_text_props(color="white", weight="bold")
        elif c == 0 or (chapter == 7 and c == 6):
            cell.set_text_props(color=BLUE if chapter == 6 else RUST if c==6 and r>=3 else TEAL, weight="bold")
    fig.text(.06, .19, note, fontsize=11, color=SUB)
    fig.text(.94, .19, result, fontsize=14, weight="bold", ha="right")
    return fig


def draw(data, profile):
    runs, layers, histories, fixed, depths, graphs, ratios, mlp = data
    yield depth_performance(runs, depths)
    yield training(histories, runs)
    yield dispersion(layers, profile)
    yield cosine(layers, profile)
    yield propagation(fixed)
    yield table(6, depths)
    yield swap()
    yield homophily(ratios, graphs)
    yield classification(ratios, mlp)
    yield gain(graphs)
    yield structure(graphs)
    yield table(7, ratios)


def export(data, profile, dest):
    font = configure()
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    for subdir in ("png", "pdf"):
        (dest/subdir).mkdir(parents=True, exist_ok=True)
    with PdfPages(dest/"Cora_figures.pdf", metadata={"CreationDate": None, "Title": "Cora GCN · 第 6、7 章"}) as book:
        for key, fig in zip(PAGES, draw(data, profile), strict=True):
            book.savefig(fig)
            if not key.startswith("T"):
                fig.savefig(dest/f"pdf/{key}.pdf", metadata={"CreationDate": None})
                fig.savefig(dest/f"png/{key}.png", dpi=300)
            plt.close(fig)
    return font
