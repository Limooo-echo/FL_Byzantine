"""Static report figures. Only standard Matplotlib primitives, no external themes."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from .design import AGGREGATORS, ATTACKS, MODES

INK, GRAY, LIGHT = "#202d3d", "#535f6d", "#d8dee4"
BLUE, TEAL = "#285782", "#167565"


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ("Noto Sans CJK SC", "Microsoft YaHei", "Source Han Sans SC", "PingFang SC", "SimHei")
    font = next((f for f in preferred if f in fonts), None)
    if not font:
        raise RuntimeError("Install Noto Sans CJK SC or Microsoft YaHei to render Chinese labels.")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": LIGHT,
        "axes.unicode_minus": False, "axes.axisbelow": True, "pdf.fonttype": 42,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlepad": 12,
        "axes.titlesize": 12, "axes.titleweight": "bold", "figure.facecolor": "white",
    })


def page(title, note, height=5):
    fig = plt.figure(figsize=(10.5, height))
    fig.text(.035, 1-.18/height, title, va="top", fontsize=15, weight="bold")
    fig.text(.035, .14/height, note, va="bottom", fontsize=9.5, color=GRAY)
    return fig


def save(fig, folder, stem):
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=180, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


def framework():
    fig = page("服务端更新流程", "攻击影响客户端上传。主比较固定标准归一化，分桶仅在 Median 和 Krum 上测试。", 3.95)
    fig.text(.96, .90, r"$w_{t+1}=w_t+\eta_s\,\mathcal{A}(\mathcal{P}(V_t))$",
             fontsize=15, color=INK, ha="right", va="center")
    ax = fig.add_axes([.025, .16, .95, .66])
    ax.set(xlim=(0, 10), ylim=(0, 3))
    ax.axis("off")
    blocks = [
        (.05, 1.12, "客户端上传", r"$V_t$"),
        (1.65, 1.68, "步数归一化", "Raw\nStandard\nCapped"),
        (3.86, 1.52, "随机分桶", "不分桶\n两人一桶"),
        (5.91, 2.36, "聚合器", "Mean     Median\nKrum     Bulyan\nNorm Clipping\nCentered Clipping"),
        (8.80, 1.15, "全局更新", r"$w_{t+1}$"),
    ]
    for i, (x, width, label, choices) in enumerate(blocks):
        ax.add_patch(Rectangle((x, .1), width, 2.27, fill=False, ec="#8da0b3", lw=1))
        ax.text(x+width/2, 2.04, label, ha="center", va="center", weight="bold", color=BLUE)
        ax.text(x+width/2, 1.01, choices, ha="center", va="center", linespacing=1.4,
                fontsize=14 if i in (0, 4) else 10.5)
        if i:
            left, w = blocks[i-1][:2]
            ax.annotate("", xy=(x-.02, 1.22), xytext=(left+w+.02, 1.22),
                        arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.2))
    ax.plot([1.65, 1.65, 5.38, 5.38], [2.5, 2.64, 2.64, 2.5], color=TEAL, lw=1.2)
    ax.text(3.515, 2.7, r"预处理  $\mathcal{P}$", ha="center", color=TEAL, fontsize=11)
    return fig


def accuracy(summary):
    fig = page("不同攻击下的测试准确率（%）",
               "* 发散按 10% 计分。Mean 在 Sign Flip 下发散 10 次，分桶 Krum 在 ALIE 下发散 6 次。其余均为实测值。", 5.6)
    fig.text(.035, .855, "标准步数归一化   ·   Dir(0.1)   ·   本地 1 / 5 / 9 步   ·   每格 10 个配对种子的均值",
             fontsize=10.3, color=GRAY)
    ax = fig.add_axes([.249, .127, .716, .63])
    methods = [(1, agg) for agg in AGGREGATORS] + [(2, "median"), (2, "krum")]
    rows = [[summary["standard", size, agg, attack] for attack in ATTACKS] for size, agg in methods]
    colors = matplotlib.colors.LinearSegmentedColormap.from_list(
        "accuracy", [(0, "#f7fafc"), (.61, "#b3d3e0"), (.71, "#427497"), (1, "#103d62")])
    ax.imshow([[r["accuracy"] for r in row] for row in rows], cmap=colors, vmin=0, vmax=85, aspect="auto")
    ax.set_xticks(range(len(ATTACKS)), ATTACKS.values())
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", pad=9, labelcolor=INK)
    ax.set_yticks(range(len(methods)), [("分桶  +  " if b == 2 else "") + AGGREGATORS[a] for b, a in methods])
    ax.tick_params(axis="y", pad=10)
    for i, row in enumerate(rows):
        for j, r in enumerate(row):
            v = r["accuracy"]
            ax.text(j, i, f"{v:.2f}" + ("*" if r["diverged"] else ""), ha="center", va="center",
                    fontsize=11.6, color="white" if v >= 60 else INK)
    for y in range(1, len(rows)):
        ax.axhline(y-.5, color="white", lw=4 if y == len(AGGREGATORS) else 1)
    for x in range(1, len(ATTACKS)):
        ax.axvline(x-.5, color="white", lw=2 if x == 1 else 1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


def intervals(ax, rows, labels, limits, ticks, color=BLUE):
    """Seed-paired differences; print estimates separately from the interval lines."""
    ax.axvline(0, color="#748393", lw=1.1)
    ax.set(xlim=limits, ylim=(len(rows)-.5, -.5), xticks=ticks)
    ax.set_yticks(range(len(rows)), labels)
    ax.grid(axis="x", color=LIGHT, linewidth=.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(pad=7)
    for i, r in enumerate(rows):
        ax.plot([r["low_pp"], r["high_pp"]], [i, i], color=color, lw=1.8, solid_capstyle="round")
        ax.plot(r["delta_pp"], i, "o", ms=6.5, color=color)
        ax.text(1.035, i, f'{r["delta_pp"]:+.2f}', transform=ax.get_yaxis_transform(),
                va="center", ha="left", color=color, fontsize=10.4)
    ax.set_xlabel("准确率差（百分点）", labelpad=7)


def scaling(summary, effects):
    fig = page("步数归一化如何改变 Krum 的选择与准确率",
               "左图按各自训练轨迹统计，每行 1,000 轮。右图为 10 个种子的配对均值差和 95% t 区间，未校正多重比较。", 4.75)
    ax = fig.add_axes([.122, .30, .296, .475])
    ax.set_title("无攻击时，各步数组被选中的轮次占比")
    ax.set(xlim=(0, 100), ylim=(2.5, -.5))
    ax.set_yticks(range(3), [m.title() for m in MODES])
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.tick_params(pad=7)
    for i, mode in enumerate(MODES):
        r = summary[mode, 1, "krum", "none"]
        start = 0
        for steps, color in zip((1, 5, 9), (BLUE, "#b9c6d4", TEAL)):
            v = 100*r[f"step_{steps}"]/r["valid_rounds"]
            ax.barh(i, v, left=start, height=.49, color=color, label=f"{steps} 步" if i == 0 else None)
            if v > 50:
                ax.text(start+v/2, i, f"{v:.1f}%", ha="center", va="center", color="white")
            start += v
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=3, frameon=False, handlelength=1.1,
              columnspacing=1.1, handletextpad=.45, fontsize=10)
    ax = fig.add_axes([.604, .30, .299, .475])
    ax.set_title("Capped 减 Standard")
    attacks = ("none", "sign_flip", "alie", "min_max")
    intervals(ax, [effects["capped_minus_standard", a] for a in attacks],
              [ATTACKS[a] for a in attacks], (-10, 20), [-10, 0, 10, 20])
    return fig


def bucketing(effects):
    fig = page("两人分桶的效果因攻击而异",
               "相同聚合器、相同种子下，分桶减不分桶。点为均值，线为未校正的配对 95% t 区间。ALIE 下分桶 Krum 含 6 次发散罚分。", 4.8)
    for agg, left, color in (("median", .154, TEAL), ("krum", .606, BLUE)):
        ax = fig.add_axes([left, .28, .288, .498])
        ax.set_title(AGGREGATORS[agg])
        intervals(ax, [effects["bucket_"+agg, a] for a in ATTACKS], list(ATTACKS.values()),
                  (-35, 21), [-30, -20, -10, 0, 10, 20], color)
    return fig


def clipping(summary, effects):
    fig = page("两种裁剪的总体准确率与类别失效",
               "左图为配对 95% t 区间，未校正多重比较。右图统计每种条件的 10 次训练中，至少一类测试图片全部识别错误的次数。", 5)
    ax = fig.add_axes([.146, .285, .278, .49])
    ax.set_title("中心裁剪减固定范数裁剪")
    intervals(ax, [effects["centered_minus_norm", a] for a in ATTACKS], ATTACKS.values(),
              (-5, 12), [-5, 0, 5, 10])
    ax = fig.add_axes([.643, .285, .296, .49])
    ax.set_title("出现零召回类别的训练次数")
    ax.set(xlim=(0, 10), ylim=(4.5, -.5), xticks=range(0, 11, 2))
    ax.set_yticks(range(5), ATTACKS.values())
    ax.tick_params(pad=7)
    ax.grid(axis="x", color=LIGHT, linewidth=.6)
    for i, (agg, color, name) in enumerate((("norm_clipping", TEAL, "固定范数裁剪"),
                                           ("centered_clipping", BLUE, "中心裁剪"))):
        y = [k + (i-.5)*.33 for k in range(5)]
        counts = [summary["standard", 1, agg, a]["zero_recall"] for a in ATTACKS]
        ax.barh(y, counts, height=.266, color=color, label=name)
        for pos, n in zip(y, counts):
            ax.text(n+.13, pos, str(n), fontsize=9.5, va="center", color=color)
    ax.legend(loc="upper center", bbox_to_anchor=(.47, -.153), frameon=False, ncol=2,
              fontsize=10, columnspacing=1.1, handletextpad=.4, handlelength=1)
    return fig


def heterogeneity(controls):
    fig = page("无攻击时的标签偏斜与候选入选率",
               "探索组 42–44，统一训练 5 步，本地学习率 0.1。按客户端最大类别占比排序后等分三组，候选率以各组参训人次为分母。", 4.95)
    def average(part, method, key):
        return mean(r[key] for r in controls if r["partition"] == part and r["aggregator"] == method)
    ax = fig.add_axes([.095, .27, .353, .505])
    ax.set_title("测试准确率（%）")
    partitions = ("IID", "Dir(0.5)", "Dir(0.1)")
    for agg, color, marker in zip(("mean", "median", "krum", "bulyan"), (INK, "#998267", BLUE, TEAL),
                                  ("o", "^", "s", "D")):
        ax.plot(range(3), [average(p, agg, "accuracy") for p in partitions], marker=marker, ms=5,
                color=color, lw=1.7, label=AGGREGATORS[agg])
    ax.set_xticks(range(3), partitions)
    ax.set(ylim=(60, 90), yticks=range(60, 91, 5))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False, ncol=4, handlelength=1,
              columnspacing=.8, handletextpad=.35, fontsize=9.5)
    ax2 = fig.add_axes([.578, .27, .362, .505])
    ax2.set_title("Bulyan 第一阶段候选率（%）")
    for p, color, marker in (("IID", GRAY, "o"), ("Dir(0.1)", TEAL, "D")):
        values = [average(p, "bulyan", k) for k in ("low", "middle", "high")]
        ax2.plot(range(3), values, marker=marker, color=color, lw=1.7, ms=5, label=p)
        for i in (0, 2):
            ax2.text(i, values[i]+(1.5 if p == "Dir(0.1)" else -2.9), f"{values[i]:.1f}", ha="center", color=color, fontsize=10)
    ax2.set(ylim=(40, 75), yticks=range(40, 76, 5))
    ax2.set_xticks(range(3), ["低集中", "中集中", "高集中"])
    ax2.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False, fontsize=10)
    for axis in (ax, ax2):
        axis.grid(axis="y", color=LIGHT, linewidth=.6)
        axis.set_xlim(-.18, 2.18)
        axis.tick_params(pad=6)
    return fig


def render(folder, summary, effects, controls):
    style()
    folder.mkdir(parents=True, exist_ok=True)
    save(framework(), folder, "01_framework")
    save(accuracy(summary), folder, "02_accuracy")
    save(scaling(summary, effects), folder, "03_scaling")
    save(bucketing(effects), folder, "04_bucketing")
    save(clipping(summary, effects), folder, "05_clipping")
    save(heterogeneity(controls), folder, "06_heterogeneity")
