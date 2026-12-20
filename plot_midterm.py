"""Midterm figures. Run: python plot_midterm.py --results-dir results --out-dir figures.

Run accuracies are fractions; summary accuracies are already percentages.
Shading and error bars show one sample standard deviation across seeds.
Missing observations remain missing, except for the requested 10% accuracy
padding after divergence. No cumulative sample counts are extrapolated.
"""

import argparse
import json
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


COLORS = dict(mean="#4C72B0", median="#DD8452", krum="#55A868", bulyan="#C44E52")
MARKERS = dict(mean="o", median="s", krum="^", bulyan="D")
ROBUST = ("median", "krum", "bulyan")
ROUNDS = np.arange(1, 101)
DIR01 = dict(partition_type="dirichlet", alpha=0.1)
ATTACK = dict(attack="sign_flip", num_malicious=6)
CLEAN = dict(attack="none", num_malicious=0)


def load_stage(directory):
    """Read purpose/*.json runs and the optional aggregated summary table."""
    runs = []
    for path in sorted(directory.glob("*/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "config" in data and "history" in data:
            data["purpose"] = path.parent.name
            runs.append(data)
    summary = directory / "summary.json"
    rows = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else []
    return runs, rows


def select(records, **criteria):
    """Filter runs or summary rows without mixing experimental conditions."""
    return [r for r in records
            if all((r.get("config", r) | {"purpose": r.get("purpose")}).get(k) == v
                   for k, v in criteria.items())]


def divergence_round(run):
    point = run.get("summary", {}).get("diverged_round")
    if point is not None:
        return int(point)
    for row in run["history"]:
        if row.get("diverged", False):
            return int(row["round"])
    if run.get("summary", {}).get("diverged") and run["history"]:
        return int(run["history"][-1]["round"])
    return None


def round_values(run, metric):
    values = np.full(100, np.nan)
    stop = divergence_round(run)
    for row in run["history"]:
        t, value = int(row["round"]), row.get(metric)
        if 1 <= t <= 100 and value is not None and np.isfinite(value):
            if metric == "test_acc" or stop is None or t < stop:
                values[t - 1] = value * (100 if metric == "test_acc" else 1)
    if metric == "test_acc" and stop is not None:
        values[max(stop - 1, 0):] = 10.0
    return values


def mean_std(values):
    """Column-wise statistics, including partially observed trajectories."""
    mean = np.full(values.shape[1], np.nan)
    std = mean.copy()
    for i, column in enumerate(values.T):
        finite = column[np.isfinite(column)]
        if finite.size:
            mean[i] = finite.mean()
            std[i] = finite.std(ddof=1) if finite.size > 1 else 0.0
    return mean, std


def curve(ax, runs, aggregator, metric="test_acc", label=None, color=None,
          linestyle="-", samples=False, marker=None):
    if not runs:
        return
    seeds = [r["config"]["seed"] for r in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Multiple configurations for one seed in {label or aggregator}")
    if len(seeds) != 3:
        warnings.warn(f"{label or aggregator}: using {len(seeds)} seed(s), expected 3")
    color = color or COLORS[aggregator]
    values = np.array([round_values(r, metric) for r in runs])
    x = ROUNDS.astype(float)
    if samples:
        # Compare seeds on a shared sample-budget grid over their common support.
        # Interpolation never invents training beyond a recorded final budget.
        trajectories = []
        for run, y in zip(runs, values):
            points = [(row["cum_samples"] / 1000, y[int(row["round"]) - 1])
                      for row in run["history"] if 1 <= int(row["round"]) <= 100]
            points = np.asarray(points, dtype=float).reshape(-1, 2)
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                return
            trajectories.append(points)
        low = max(p[0, 0] for p in trajectories)
        high = min(p[-1, 0] for p in trajectories)
        if low > high:
            warnings.warn("No common sample-budget support; skipping curve")
            return
        x = np.unique(np.concatenate([p[:, 0] for p in trajectories]))
        x = x[(x >= low) & (x <= high)]
        values = np.array([np.interp(x, p[:, 0], p[:, 1]) for p in trajectories])
    mean, std = mean_std(values)
    valid = np.isfinite(mean)
    if not valid.any():
        return
    x, mean, std = x[valid], mean[valid], std[valid]
    lower = mean - std
    if metric == "zeta2":
        positive = mean > 0
        x, mean, std, lower = x[positive], mean[positive], std[positive], lower[positive]
        # A log axis cannot display the nonpositive part of a symmetric interval.
        lower = np.maximum(lower, np.finfo(float).tiny)
    ax.plot(x, mean, color=color, ls=linestyle, marker=marker or MARKERS[aggregator],
            markevery=max(1, len(x) // 10), ms=3, label=label or aggregator.title())
    ax.fill_between(x, lower, mean + std, color=color, alpha=0.15, linewidth=0)
    if metric == "test_acc":
        for run in runs:
            stop = divergence_round(run)
            if stop is not None and 1 <= stop <= 100:
                position = stop
                if samples:
                    row = next((h for h in run["history"] if h["round"] == stop), None)
                    if row is None:
                        continue
                    position = row["cum_samples"] / 1000
                ax.plot(position, 10, "x", color=color, ms=5, mew=1.2)


def summary_value(rows, **criteria):
    selected = select(rows, **criteria)
    if len(selected) > 1:
        raise ValueError(f"Ambiguous summary selection: {criteria}")
    if not selected:
        return np.nan, np.nan
    row = selected[0]
    value, std = row.get("Acc_attack"), row.get("Acc_attack_std")
    return (float(value) if value is not None else np.nan,
            float(std) if std is not None else np.nan)


def finish(fig, axes, out_dir, name):
    for ax in np.asarray(axes).flat:
        ax.set_axisbelow(True)
        ax.grid(True, color="0.9", linewidth=0.6)
        if not ax.has_data():
            ax.text(0.5, 0.5, "Data unavailable", ha="center", va="center", transform=ax.transAxes)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{suffix}", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf and {name}.png")


def fig1_stage1_curves(runs, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    for ax, (partition, alpha, title) in zip(axes, [
            ("iid", None, "IID"), ("dirichlet", 0.5, "Dir(0.5)"),
            ("dirichlet", 0.1, "Dir(0.1)")]):
        context = dict(purpose="primary", partition_type=partition,
                       system_mode="homo", step_norm=False, dropout_k=0)
        if alpha is not None:
            context["alpha"] = alpha
        for agg in COLORS:
            curve(ax, select(runs, **context, **ATTACK, aggregator=agg), agg)
        curve(ax, select(runs, **context, **CLEAN, aggregator="mean"), "mean",
              label="Clean Mean (f=0)", color="0.45", linestyle="--")
        ax.set(title=title, xlabel="Communication round", xlim=(1, 100), ylim=(0, 100))
    axes[0].set_ylabel("Test accuracy (%)")
    handles = [Line2D([], [], color=COLORS[a], marker=MARKERS[a], label=a.title()) for a in COLORS]
    handles.append(Line2D([], [], color="0.45", ls="--", label="Clean Mean (f=0)"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    finish(fig, axes, out_dir, "fig1_stage1_curves")


def fig2_zeta_and_error(runs, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1))
    context = dict(purpose="primary", system_mode="homo", step_norm=False, dropout_k=0)
    for partition, alpha, label, color, marker in [
            ("iid", None, "IID", "#4C72B0", "o"),
            ("dirichlet", 0.5, "Dir(0.5)", "#DD8452", "s"),
            ("dirichlet", 0.1, "Dir(0.1)", "#55A868", "^")]:
        criteria = dict(context, partition_type=partition, aggregator="mean", **CLEAN)
        if alpha is not None:
            criteria["alpha"] = alpha
        curve(axes[0], select(runs, **criteria), "mean", metric="zeta2",
              label=label, color=color, marker=marker)
    axes[0].set(yscale="log", ylabel=r"Gradient heterogeneity $\zeta^2(w_t)$",
                title="Clean Mean (f=0)")
    for agg in COLORS:
        curve(axes[1], select(runs, **context, **DIR01, **ATTACK, aggregator=agg),
              agg, metric="agg_error_e")
    axes[1].set(ylabel=r"Relative aggregation error $e_t$", title="Dir(0.1), f=6, sign flip")
    for ax in axes:
        ax.set(xlabel="Communication round", xlim=(1, 100))
        if ax.has_data():
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    finish(fig, axes, out_dir, "fig2_zeta_and_error")


def fig3_stage2_stepnorm(rows, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    modes = [("homo", False), ("hetero", False), ("hetero", True)]
    base = dict(DIR01, dropout_k=0)
    x, width = np.arange(3), 0.24
    for j, agg in enumerate(ROBUST):
        stats = [summary_value(rows, **base, **ATTACK, purpose="primary", eta_s_scale=1.0,
                               system_mode=mode, step_norm=norm, aggregator=agg) for mode, norm in modes]
        means, stds = np.array(stats).T
        valid = np.isfinite(means)
        bars = axes[0].bar((x + (j - 1) * width)[valid], means[valid], width,
                           yerr=stds[valid], capsize=2, color=COLORS[agg], label=agg.title())
        axes[0].bar_label(bars, fmt="%.1f", padding=3, fontsize=7)
        scales = np.array([0.5, 1.0, 2.0])
        stats = [summary_value(rows, **base, **ATTACK, purpose="eta_s_sensitivity",
                               eta_s_scale=scale, system_mode="hetero", step_norm=True,
                               aggregator=agg) for scale in scales]
        # Some exports keep the 1x result only in primary/.
        if not np.isfinite(stats[1][0]):
            stats[1] = summary_value(rows, **base, **ATTACK, purpose="primary", eta_s_scale=1.0,
                                     system_mode="hetero", step_norm=True, aggregator=agg)
        means, stds = np.array(stats).T
        axes[1].errorbar(np.arange(3), means, yerr=stds, capsize=3, color=COLORS[agg],
                         marker=MARKERS[agg], label=agg.title())
    # Each setting has its own tuned Clean-Mean baseline; do not pool them.
    for i, (mode, norm) in enumerate(modes):
        clean, _ = summary_value(rows, **base, **CLEAN, purpose="primary", eta_s_scale=1.0,
                                  system_mode=mode, step_norm=norm, aggregator="mean")
        if np.isfinite(clean):
            axes[0].plot([i - 0.43, i + 0.43], [clean, clean], "--", color="0.4",
                         label="Clean Mean (f=0)" if i == 0 else "_nolegend_")
    axes[0].set(xticks=x, xticklabels=["Homo (E=5)", "Hetero (Raw)", "Hetero (+StepNorm)"],
                title="Dir(0.1), f=6, sign flip")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[1].set(xticks=np.arange(3), xticklabels=["0.5x", "1.0x", "2.0x"],
                xlabel=r"Server learning-rate scale", title="Hetero (+StepNorm)")
    for ax in axes:
        ax.set(ylabel="Test accuracy (%)", ylim=(0, 110))
    axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    finish(fig, axes, out_dir, "fig3_stage2_stepnorm")


def fig4_stage3_extensions(runs, rows, full_runs, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    base = dict(DIR01, system_mode="hetero")
    for agg in ROBUST:
        for source, purpose, dropout, style in [
                (full_runs, "primary", 0, "-"), (runs, "dropout", 3, "--")]:
            chosen = select(source, **base, **ATTACK, step_norm=True, aggregator=agg,
                            dropout_k=dropout, purpose=purpose)
            curve(axes[0], chosen, agg, samples=True, linestyle=style,
                  label=agg.title() if dropout == 0 else "_nolegend_")
    axes[0].set(xlabel="Cumulative processed samples (thousands)", ylabel="Test accuracy (%)",
                title="Dir(0.1), Hetero (+StepNorm)", ylim=(0, 100))
    handles = [Line2D([], [], color=COLORS[a], marker=MARKERS[a], label=a.title()) for a in ROBUST]
    handles += [Line2D([], [], color="0.4", ls=ls, label=label) for ls, label in
                [("-", r"Full ($m_t=30$)"), ("--", r"Dropout ($m_t=27$)")]]
    axes[0].legend(handles=handles, frameon=False, fontsize=7, ncol=2)
    conditions = [("none", True, 0), ("whitebox_copy_norm", False, 6),
                  ("whitebox_copy_norm", True, 6), ("whitebox_copy_raw", True, 6)]
    stats = {}
    for agg in (*ROBUST, "mean"):
        stats[agg] = np.array([summary_value(rows, **base, purpose="whitebox", dropout_k=0,
                                            eta_s_scale=1.0, aggregator=agg, attack=attack,
                                            step_norm=norm, num_malicious=f)
                               for attack, norm, f in conditions]).T
    aggregators = [a for a in (*ROBUST, "mean") if np.isfinite(stats[a][0]).any()]
    width = 0.8 / max(1, len(aggregators))
    for j, agg in enumerate(aggregators):
        means, stds = stats[agg]
        valid = np.isfinite(means)
        positions = np.arange(4) + (j - (len(aggregators) - 1) / 2) * width
        axes[1].bar(positions[valid], means[valid], width, yerr=stds[valid], capsize=2,
                    color=COLORS[agg], label=agg.title())
    axes[1].set(xticks=np.arange(4), xticklabels=["Clean", "Copy-Norm\n(No Norm)",
                "Copy-Norm\n(+StepNorm)", "Copy-Raw\n(+StepNorm)"],
                ylabel="Test accuracy (%)", ylim=(0, 110), title="White-box replication order")
    axes[1].tick_params(axis="x", labelsize=7)
    if aggregators:
        axes[1].legend(frameon=False, ncol=2, fontsize=7)
    # The clean group uses the matching StepNorm=True clean condition.
    fig.tight_layout()
    finish(fig, axes, out_dir, "fig4_stage3_extensions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stages = {}
    for stage in ("stage1", "stage2", "stage3_preview"):
        directory = args.results_dir / stage
        if directory.is_dir():
            stages[stage] = load_stage(directory)
        else:
            print(f"Skipping {stage}: {directory} does not exist")
    if "stage1" in stages:
        fig1_stage1_curves(stages["stage1"][0], args.out_dir)
        fig2_zeta_and_error(stages["stage1"][0], args.out_dir)
    if "stage2" in stages:
        fig3_stage2_stepnorm(stages["stage2"][1], args.out_dir)
    if "stage3_preview" in stages:
        if "stage2" not in stages:
            warnings.warn("Stage 2 unavailable: full-participation curves will be omitted")
        fig4_stage3_extensions(*stages["stage3_preview"],
                               stages.get("stage2", ([], []))[0], args.out_dir)


if __name__ == "__main__":
    main()
