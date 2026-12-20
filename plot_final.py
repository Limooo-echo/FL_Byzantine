"""Generate the final figures after summarize_results.py and analyze_selection.py.

Render only observed values. Blank heatmap cells are unavailable or excluded. Per-seed
metrics are aggregated last. Plots use the pre-specified exploratory cohorts (42–44);
independent validation results have a separate heatmap and paired-effect tables.
"""
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.report_helpers import METHODS, archive_tasks, load_run, root_arg, write_json
from scripts.whitebox import STANDARD, comparison_row


INK = "#163147"
MUTED = "#435E70"
BLUE, TEAL, CLAY = "#2866B1", "#008373", "#B64B31"
COLORS = dict(zip(METHODS, ("#667687", "#A95813", "#A23638", BLUE, "#704796",
                           TEAL, "#AC336E", "#357236", "#156177", "#725336", "#C25709")))
NAMES = dict(METHODS)
NAMES["krum_raw"] = "Krum · raw"
KRUM = ("krum_raw", "krum_standard", "krum_capped")
CLASSIC = ("mean", "median", "krum_raw", "bulyan")
ATTACKS = ["none", "sign_flip", "whitebox_copy_norm", "whitebox_copy_raw"]
LABELS = ["Clean", "Sign flip", "Copy norm", "Copy raw"]
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
EARLY_NOTE = "Seeds 42–44 · points show available seed means ± sample SD"
PENALTY = "10% penalty for divergence"


def read_table(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run summarize_results.py and analyze_selection.py first.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def has(r, *stages):
    return any(s in r["stages"].split("|") for s in stages)


def pick(rows, **criteria):
    return [r for r in rows if all(r[k] == str(v) for k, v in criteria.items())]


def estimate(rows, field, scale=1.):
    xs = [scale * float(r[field]) for r in rows if r[field] not in (None, "")]
    return (mean(xs) if xs else np.nan, stdev(xs) if len(xs) > 1 else np.nan, len(xs))


def label(r):
    return "IID" if r["partition_type"] == "iid" else "Dir(" + r["alpha"] + ")"


def canvas(ncols=1, height=3.65, width=8.25):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), squeeze=False)
    return fig, axes[0]


def dot_curve(ax, samples, title, color, dx=0.0):
    x = np.arange(len(samples), dtype=float) + dx
    y, err, _ = np.asarray(samples, dtype=float).T
    if not np.isfinite(y).any():
        return
    ax.plot(x, y, "o-", color=color, lw=1.65, ms=5.5, label=title)
    valid = np.isfinite(err) & np.isfinite(y)
    if valid.any():
        ax.errorbar(x[valid], y[valid], err[valid], color=color, fmt="none", capsize=3)


def shared_legend(fig, axes):
    pairs = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        pairs.update(zip(labels, handles))
    if pairs:
        fig.legend(pairs.values(), pairs.keys(), loc="lower center", ncol=min(4, len(pairs)),
                   frameon=False, bbox_to_anchor=(0.5, 0.07), columnspacing=1.25, handlelength=1.4)


def heatmap(ax, matrix, labels, methods, unit, vmax=100, expected=3):
    values, _, n = np.asarray(matrix).transpose(2, 0, 1)
    ax.imshow(np.ma.masked_invalid(values), interpolation="nearest", vmin=0, vmax=vmax,
              aspect="auto", cmap="YlGnBu")
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=30 if len(labels) > 6 else 0, ha="center")
    ax.set_yticks(range(len(methods)), [NAMES[m] for m in methods])
    ax.set_title(unit, pad=10)
    for (i, j), x in np.ndenumerate(values):
        if np.isfinite(x):
            text = f"{x:.1f}" + (f"\n(n={int(n[i, j])})" if n[i, j] != expected else "")
            ax.text(j, i, text, color="white" if x > 60 else INK, ha="center", va="center",
                    fontsize=9.5, linespacing=1)


class Figures:
    def __init__(self, root):
        self.root = Path(root)
        self.out = self.root / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.report = {}
        self.runs = read_table(self.root / "summaries/runs.csv")
        self.groups = read_table(self.root / "diagnostics/by_group.csv")
        self.classes = read_table(self.root / "diagnostics/by_class.csv")
        self.info = read_table(self.root / "diagnostics/by_run.csv")
        self.manifest = {x["id"]: x for x in archive_tasks(self.root)}
        self.raw = {}

    def history(self, row):
        key = row["id"]
        if key not in self.raw:
            data = load_run(self.root, self.manifest[key])
            self.raw[key] = data["history"] if data is not None else []
        return self.raw[key]

    def trace(self, ax, runs, metric, title, color, diagnostic=False):
        if not runs:
            return
        values = {}
        for r in runs:
            for h in self.history(r):
                if h.get("diverged"):
                    continue
                m = (h.get("diagnostics", {}) if diagnostic else h).get(metric)
                if m is not None and np.isfinite(m):
                    values.setdefault(h["round"], []).append(m)
        if not values:
            return
        x = sorted(values)
        means = np.array([mean(values[i]) for i in x])
        sd = np.array([stdev(values[i]) if len(values[i]) > 1 else np.nan for i in x])
        ax.plot(x, means, lw=1.7, color=color, label=title, marker="o" if len(x) < 15 else None, ms=3)
        ax.fill_between(x, means - sd, means + sd, color=color, alpha=.11)

    def save(self, name, fig, note="", legend=False):
        if not any(a.has_data() or a.texts for a in fig.axes):
            plt.close(fig)
            self.report[name] = "no measurements available"
            return
        for ax in fig.axes:
            if not ax.has_data() and not ax.texts:
                ax.text(.5, .5, "No eligible observations yet", transform=ax.transAxes, color=MUTED,
                        ha="center", va="center", bbox={"color": "white", "pad": 5})
        if legend:
            shared_legend(fig, fig.axes)
        if note:
            fig.text(.5, .022, note, ha="center", va="bottom", fontsize=9.5, color=MUTED)
        fig.tight_layout(rect=(0., .18 if legend else .08 if note else 0., 1., 1.), w_pad=1.5)
        for ext in ("pdf", "png"):
            path = self.out / (name + "." + ext)
            tmp = path.with_suffix(path.suffix + ".tmp")
            fig.savefig(tmp, format=ext, dpi=270)
            tmp.replace(path)
        plt.close(fig)
        self.report[name] = "rendered"

    def flow(self):
        fig, (ax,) = canvas(height=3.2)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        stages = [("01   Clients", "30 local datasets\n1, 5 or 9 SGD steps"),
                  ("02   Upload", "Raw changes or\nclient momentum"),
                  ("03   Attack", "Clean, sign flip or\nwhite-box copying"),
                  ("04   Scaling", "Raw, standard or\ncapped step scaling"),
                  ("05   Defense", "Optional bucketing\nthen aggregation"),
                  ("06   Server", "Apply global update\nEvaluate and repeat")]
        pts = [(.16, .75), (.5, .75), (.84, .75), (.84, .25), (.5, .25), (.16, .25)]
        for i, ((title, detail), (x, y)) in enumerate(zip(stages, pts)):
            color = [BLUE, BLUE, CLAY, TEAL, TEAL, INK][i]
            ax.text(x, y + .095, title, color=color, fontsize=12, weight="bold", ha="center", va="center")
            ax.text(x, y - .055, detail, fontsize=10.5, ha="center", va="center", color=INK)
            if i:
                px, py = pts[i - 1]
                dx, dy = np.sign(x - px), np.sign(y - py)
                ax.annotate("", xy=(x - dx * .126, y - dy * .16),
                            xytext=(px + dx * .126, py + dy * .16),
                            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6))
        self.save("fig01_pipeline", fig, "Honest identities are used for simulation and diagnostics only.")

    def heterogeneity(self):
        stage1 = [r for r in self.runs if has(r, "stage1")]
        fig, axes = canvas(2, height=4)
        for ax, f in zip(axes, [0, 6]):
            data = pick(stage1, num_malicious=f)
            for j, method in enumerate(CLASSIC):
                rows = pick(data, method=method)
                samples = [estimate([r for r in rows if label(r) == x], "Acc_attack")
                           for x in ("IID", "Dir(0.5)", "Dir(0.1)")]
                dot_curve(ax, samples, "Krum" if method == "krum_raw" else NAMES[method],
                          COLORS[method], .035 * (j - 1.5))
            ax.set(xticks=[0, 1, 2], xticklabels=["IID", "Dir(0.5)", "Dir(0.1)"], xlabel="Partition",
                   ylabel="Test accuracy (%)", ylim=(0, 100), xlim=(-.2, 2.2),
                   title="Clean" if not f else "Sign flip · 6 malicious clients")
        self.save("fig02_heterogeneity", fig, EARLY_NOTE + " · " + PENALTY, True)

        fig, axes = canvas(2, height=4.25)
        for x, c in zip(("IID", "Dir(0.5)", "Dir(0.1)"), (BLUE, TEAL, CLAY)):
            rows = [r for r in pick(stage1, method="mean", num_malicious=0) if label(r) == x]
            self.trace(axes[0], rows, "zeta2", x, c)
        axes[0].set(title="Clean Mean", ylabel="Gradient dissimilarity $\\hat{\\zeta}^2$",
                    xlabel="Communication round")
        if axes[0].has_data() and any(np.any(line.get_ydata() > 0) for line in axes[0].lines):
            axes[0].set_yscale("log")
        for method in CLASSIC:
            rows = pick(stage1, method=method, num_malicious=6, alpha=0.1)
            self.trace(axes[1], rows, "agg_error_e", "Krum" if method == "krum_raw" else NAMES[method],
                       COLORS[method])
        axes[1].set(title="Dir(0.1) · sign flip", ylabel="Relative error $e_t$", xlabel="Communication round")
        for ax in axes:
            if ax.has_data():
                ax.legend(fontsize=9, frameon=False)
        self.save("fig03_error", fig, "Shading shows ±1 SD across available seeds · trajectories end at divergence")

    def selection(self):
        fig, axes = canvas(2, height=4)
        for ax, attack in zip(axes, ATTACKS[:2]):
            cases = [r for r in self.groups if has(r, "A") and r["grouping"] == "steps" and r["attack"] == attack]
            for j, method in enumerate(KRUM):
                samples = [estimate(pick(cases, method=method, level=s), "selection_rate", 100) for s in (1, 5, 9)]
                dot_curve(ax, samples, NAMES[method], COLORS[method], (j - 1) * .03)
            ax.set(title="Clean" if attack == "none" else "Sign flip", xticks=range(3),
                   xticklabels=["1", "5", "9"], xlabel="Client SGD steps", ylabel="Honest selection rate (%)")
        self.save("fig04_steps", fig, "Selected honest client-rounds / eligible honest client-rounds · Dir(0.1) · ±1 SD", True)
        fig, axes = canvas(2, height=4)
        for ax, method in zip(axes, ("krum_raw", "bulyan")):
            for i, (stage, attack, title, color) in enumerate([
                    ("E", "none", "IID · clean", BLUE), ("B", "none", "Dir(0.1) · clean", TEAL),
                    ("B", "sign_flip", "Dir(0.1) · sign flip", CLAY)]):
                rows = [r for r in self.groups if r["grouping"] == "dominance" and has(r, stage)
                        and r["attack"] == attack and r["method"] == method]
                samples = [estimate(pick(rows, level=x), "selection_rate", 100) for x in ("low", "mid", "high")]
                dot_curve(ax, samples, title, color, (i - 1) * .03)
            ax.set(xticks=range(3), xticklabels=["Low", "Middle", "High"], ylabel="Honest selection rate (%)",
                   xlabel="Dominant label share · tercile", title="Krum" if method == "krum_raw" else "Bulyan candidates")
        self.save("fig05_concentration", fig, "Fixed local steps (5) · terciles computed within each honest client set · ±1 SD", True)

        rows = [r for r in self.classes if (has(r, "A") or comparison_row(r, "exploratory"))
                and r["attack"] == "sign_flip" and r["recall"]]
        methods = [m for m in METHODS if pick(rows, method=m)]
        fig, (ax,) = canvas(height=1.85 + .47 * max(len(methods), 3), width=9.3)
        if methods:
            matrix = [[estimate(pick(rows, method=m, label=k), "recall", 100) for k in range(10)] for m in methods]
            heatmap(ax, matrix, CLASSES, methods, "Class recall (%) · Dir(0.1) · sign flip")
        self.save("fig06_recall", fig, "Diverged runs excluded · cells with fewer than three seeds are marked")

    def comparison(self):
        rows = [r for r in self.runs if comparison_row(r, "exploratory")]
        methods = [m for m in STANDARD if pick(rows, method=m)]
        fig, (ax,) = canvas(height=1.45 + .50 * max(len(methods), 3))
        if methods:
            matrix = [[estimate(pick(rows, method=m, attack=a), "Acc_attack") for a in ATTACKS] for m in methods]
            heatmap(ax, matrix, LABELS, methods, "Test accuracy (%) · Dir(0.1) · standard normalization")
        self.save("fig07_defenses", fig, "Exploratory seeds 42–44 · n=3 unless marked · " + PENALTY)

        if any(t["archive"] == "additional" for t in self.manifest.values()):
            rows = [r for r in self.runs if comparison_row(r, "validation")]
            fig, (ax,) = canvas(height=6.4)
            if rows:
                matrix = [[estimate(pick(rows, method=m, attack=a), "Acc_attack") for a in ATTACKS]
                          for m in STANDARD]
                heatmap(ax, matrix, LABELS, STANDARD, "Test accuracy (%) · independent seeds 45–54", expected=10)
            self.save("fig13_validation", fig, "Blank cells are unavailable · n=10 unless marked · " + PENALTY)

        fig, axes = canvas(2, height=4.1)
        for ax, lr in zip(axes, (.05, .1)):
            for i, attack in enumerate(ATTACKS[:2]):
                rows = [r for r in pick(self.runs, eta_l=lr, attack=attack)
                        if has(r, "F3", "A", "C") and r["method"] in KRUM[1:]]
                xs = [1.5, 2., 2.5, 3., 4., 5.]
                points = [estimate([r for r in rows if (5 if r["norm_mode"] == "standard" else
                                                         float(r["norm_cap"])) == x], "Acc_attack") for x in xs]
                dot_curve(ax, points, LABELS[i], (TEAL, CLAY)[i])
            ax.set(title=f"Local learning rate {lr}", xticks=range(6), xticklabels=["1.5", "2", "2.5", "3", "4", "5"],
                   ylabel="Test accuracy (%)", xlabel="Cap (5 = standard)", xlim=(-.2, 5.2))
        self.save("fig08_caps", fig, "Krum · Dir(0.1) · prespecified cap 2.5 · missing configurations are left blank", True)

        fig, axes = canvas(2, height=4.2)
        for ax, field, title in zip(axes, ("cosine", "norm_ratio"), ("Cosine similarity", "Norm ratio")):
            for m in KRUM:
                rows = [r for r in self.runs if has(r, "A") and r["attack"] == "sign_flip" and r["method"] == m]
                self.trace(ax, rows, field, NAMES[m], COLORS[m], diagnostic=True)
            ax.set(title=title, xlabel="Communication round", ylabel="Cosine" if field == "cosine" else "Ratio")
        self.save("fig09_geometry", fig, "Krum vs. honest mean update · sign flip · shading shows ±1 SD", True)

    def buckets(self):
        fig, axes = canvas(2, height=4.35)
        x = np.arange(4)
        for m, marker in zip(("bucket_median", "bucket_krum"), ("o", "s")):
            rows = [r for r in self.info if has(r, "main") and r["method"] == m]
            for r in rows:
                before = float(r["honest_input_dispersion"] or 0.)
                after = r["clean_bucket_dispersion"]
                r["relative"] = float(after) / before if before and after else None
            for ax, field in zip(axes, ("relative", "contaminated_bucket_count")):
                samples = [estimate(pick(rows, attack=a), field) for a in ATTACKS]
                dot_curve(ax, samples, NAMES[m], COLORS[m], -.04 if marker == "o" else .04)
                ax.set_xticks(x, LABELS, rotation=23, ha="right")
        axes[0].set(title="Honest dispersion", ylabel="Pure buckets / individual updates")
        axes[1].set(title="Bucket contamination", ylabel="Mean contaminated buckets of 15")
        self.save("fig10_buckets", fig, "Two clients per bucket · ratio of within-run mean squared dispersions · ±1 SD", True)

    def extensions(self):
        fig, axes = canvas(2, height=4.65)
        primary = [r for r in self.runs if has(r, "stage2", "stage3_preview")
                   and r["system_mode"] == "hetero" and r["norm_mode"] == "standard" and float(r["eta_s"]) == 1]
        for ax, settings, title in [
                (axes[0], [("sign_flip", 0, "Full"), ("sign_flip", 3, "3 absent")], "Participation · sign flip"),
                (axes[1], [("whitebox_copy_norm", 0, "Copy norm"), ("whitebox_copy_raw", 0, "Copy raw")], "White-box copying")]:
            for m in ("median", "krum_standard", "bulyan"):
                pairs = [pick(primary, method=m, attack=a, dropout_k=k) for a, k, _ in settings]
                common = set.intersection(*[{r["seed"] for r in group} for group in pairs])
                samples = [estimate([r for r in group if r["seed"] in common], "Acc_attack") for group in pairs]
                dot_curve(ax, samples, NAMES[m], COLORS[m])
            ax.set(xticks=[0, 1], xticklabels=[s[-1] for s in settings], title=title, xlim=(-.2, 1.2),
                   ylabel="Test accuracy (%)")
        self.save("fig11_extensions", fig, "Matched seeds · standard normalization · 27 participants still have 20% expected malicious share", True)

        fig, (ax,) = canvas(height=4.85)
        file = self.root / "summaries/benchmark_aggregation.csv"
        benchmark = read_table(file) if file.exists() else []
        extra = self.root / "additional/summaries/benchmark_aggregation.csv"
        if extra.exists():
            benchmark.extend(pick(read_table(extra), method="norm_clipping"))
        data = [r for r in self.runs if (has(r, "A") or comparison_row(r, "exploratory"))
                and r["attack"] == "sign_flip"]
        for m in METHODS:
            timings = pick(benchmark, method=m, scope="full")
            y, sd, n = estimate(pick(data, method=m), "Acc_attack")
            if timings and n:
                x = float(timings[0]["median_ms"])
                if x > 0:
                    ax.errorbar([x], [y], yerr=[sd] if n > 1 else None, color=COLORS[m],
                                fmt="D" if m == "norm_clipping" else "o",
                                ms=7, capsize=3, label=NAMES[m])
        if ax.has_data():
            ax.set_xscale("log")
            ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
        ax.set(title="Cost and robustness · sign flip", xlabel="Single-process median aggregation + preprocessing (ms)",
               ylabel="Test accuracy (%)")
        self.save("fig12_cost", fig, "Dir(0.1) · heterogeneous local steps · ±1 SD · " + PENALTY)

    def norm_clipping(self):
        main = [r for r in self.info if has(r, "F10") and r["cohort"] == "validation"]
        sweep = [r for r in self.runs if has(r, "F10", "F11") and r["cohort"] == "exploratory"]
        if not main and not sweep:
            return
        fig, (left, right) = canvas(2, height=4.6, width=10.8)
        y = np.arange(4)
        for field, name, color, offset in (("honest_clip_share", "Honest", BLUE, -.15),
                                           ("malicious_clip_share", "Malicious", CLAY, .15)):
            for i, attack in enumerate(ATTACKS):
                x, sd, n = estimate(pick(main, attack=attack), field, 100)
                if n:
                    left.barh(i + offset, x, height=.26, color=color,
                              label=name if i == int(field == "malicious_clip_share") else None)
                    left.text(x + 1.4, i + offset, f"{x:.1f}", va="center", fontsize=9, color=INK)
        left.set(yticks=y, yticklabels=LABELS, xlim=(0, 116), xticks=range(0, 101, 25),
                 ylim=(3.5, -.5), title="Uploads clipped at S (%)", xlabel="Validation seeds 45–54")
        left.grid(False, axis="y")
        for j, (scale, name, color) in enumerate(((.5, "0.5 S", MUTED), (1., "S", TEAL), (2., "2 S", INK))):
            for i, attack in enumerate(ATTACKS):
                rows = [r for r in sweep if r["attack"] == attack and float(r["clip_radius_scale"]) == scale]
                x, sd, n = estimate(rows, "Acc_attack")
                if n:
                    right.errorbar(x, i + .19*(j-1), xerr=sd if n > 1 else None,
                                   fmt=("s", "o", "^")[j], color=color, capsize=3, ms=6,
                                   label=name if i == 0 else None)
        right.set(yticks=y, yticklabels=LABELS, ylim=(3.5, -.5), title="Test accuracy (%)",
                  xlabel="Exploratory seeds 42–44 · mean ± SD")
        right.grid(False, axis="y")
        right.margins(x=.1)
        for ax in (left, right):
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, ncol=3, bbox_to_anchor=(.5, -.24), loc="upper center")
        self.save("fig14_norm_clipping", fig,
                  "Fixed L2 radius S = 0.33323 · equal weight per seed · no malicious uploads in clean rounds")

    def render(self):
        self.flow()
        self.heterogeneity()
        self.selection()
        self.comparison()
        self.buckets()
        self.extensions()
        self.norm_clipping()
        write_json(self.out / "index.json", self.report)
        print(f"Rendered {sum(x == 'rendered' for x in self.report.values())} figures. See {self.out / 'index.json'}")


def render(root):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 12.5,
                         "axes.titleweight": "bold", "axes.titlecolor": INK, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#A0ADB8", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": "#DEE5EA", "grid.linewidth": .7, "xtick.color": MUTED, "ytick.color": MUTED,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        Figures(root).render()


if __name__ == "__main__":
    render(root_arg(__doc__))
