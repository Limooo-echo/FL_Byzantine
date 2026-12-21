"""Generate paired 95% t-CI table and publication-grade comparison figure for ALIE & Min-Max."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


REPO = Path(__file__).resolve().parents[1]
OUT_STRONG = REPO / "results/final/strong_attacks"
OUT_PROV = REPO / "results/final/provenance"
OUT_FIG = REPO / "results/final/figures"

METHOD_ORDER = [
    ("centered_clipping", "Centered\nClipping"),
    ("norm_clipping", "Norm\nClipping"),
    ("bulyan", "Bulyan"),
    ("median", "Median"),
    ("bucket_krum", "Bucket-\nKrum"),
    ("bucket_median", "Bucket-\nMedian"),
    ("krum_capped", "Krum\n(Capped)"),
    ("krum_standard", "Krum\n(Std)"),
    ("momentum_krum", "Momentum-\nKrum"),
    ("mean", "Mean"),
]


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_provenance(strong_src):
    manifest = json.loads((strong_src / "manifest.json").read_bytes())
    env = json.loads((strong_src / "environment.json").read_bytes())
    status = json.loads((strong_src / "status.json").read_bytes())
    checksums = json.loads((strong_src / "checksums.json").read_bytes())
    prov = dict(
        tasks=manifest["n_tasks"],
        verified=len(checksums),
        missing=manifest["n_tasks"] - len(checksums),
        states=status["counts"],
        priorities=manifest["priority_counts"],
        stages=manifest["stage_counts"],
        environment=env,
        source_sha256=manifest["source_sha256"],
    )
    OUT_PROV.mkdir(parents=True, exist_ok=True)
    (OUT_PROV / "strong_attacks.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")


def build_paired_effects(strong_runs):
    val = [r for r in strong_runs if r["cohort"] == "validation"]
    by = {(r["attack"], r["method"], int(r["seed"])): r for r in val}
    pairs = [
        ("centered_clipping", "norm_clipping"),
        ("centered_clipping", "bulyan"),
        ("centered_clipping", "median"),
        ("centered_clipping", "krum_standard"),
        ("centered_clipping", "bucket_krum"),
        ("centered_clipping", "mean"),
        ("norm_clipping", "bulyan"),
        ("norm_clipping", "krum_standard"),
        ("krum_capped", "krum_standard"),
    ]
    out_rows = []
    for atk in ("alie", "min_max"):
        for m1, m2 in pairs:
            v1 = [float(by[(atk, m1, s)]["acc"]) for s in range(45, 55)]
            v2 = [float(by[(atk, m2, s)]["acc"]) for s in range(45, 55)]
            d1 = sum(int(by[(atk, m1, s)]["diverged"]) for s in range(45, 55))
            d2 = sum(int(by[(atk, m2, s)]["diverged"]) for s in range(45, 55))
            diffs = [a - b for a, b in zip(v1, v2)]
            mean = statistics.mean(diffs)
            sd = statistics.stdev(diffs)
            half = stats.t.ppf(0.975, len(diffs) - 1) * sd / math.sqrt(len(diffs))
            out_rows.append(dict(
                attack=atk, method=m1, reference=m2, cohort="validation",
                n_pairs=len(diffs), seeds="|".join(str(s) for s in range(45, 55)),
                method_diverged=d1, reference_diverged=d2,
                method_acc=round(statistics.mean(v1), 4),
                reference_acc=round(statistics.mean(v2), 4),
                delta_pp=round(mean, 4), sd_pp=round(sd, 4),
                ci95_low_pp=round(mean - half, 4), ci95_high_pp=round(mean + half, 4),
            ))
    OUT_STRONG.mkdir(parents=True, exist_ok=True)
    with (OUT_STRONG / "paired_effects.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)


def plot_figure(strong_summary):
    base_summary = load_csv(REPO / "results/final/summaries/summary.csv")
    # Extract 10-seed validation accuracy mean & std
    grid = {}
    for r in base_summary:
        if r.get("cohort") == "validation":
            grid[(r["method"], r["attack"])] = (float(r["Acc_attack"]), float(r["Acc_attack_std"]), int(r["n_diverged"]))
    for r in strong_summary:
        if r.get("cohort") == "validation":
            grid[(r["method"], r["attack"])] = (float(r["Acc"]), float(r["Acc_std"]), int(r["diverged"]))

    attacks = [
        ("none", "Clean (f=0)", "#6B7280"),
        ("sign_flip", "Sign Flip (-5x)", "#3B82F6"),
        ("whitebox_copy_norm", "Copy-Norm", "#10B981"),
        ("alie", "ALIE (z=1.5)", "#F59E0B"),
        ("min_max", "Min-Max (NDSS'21)", "#DC2626"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    x = np.arange(len(METHOD_ORDER))
    n_atk = len(attacks)
    width = 0.155
    for j, (atk, label, color) in enumerate(attacks):
        means, stds, divs, positions = [], [], [], []
        for i, (m, _) in enumerate(METHOD_ORDER):
            if (m, atk) in grid:
                mu, sd, dv = grid[(m, atk)]
                positions.append(x[i] + (j - (n_atk - 1) / 2) * width)
                means.append(mu)
                stds.append(sd)
                divs.append(dv)
        bars = ax.bar(positions, means, width, yerr=stds, capsize=2.2,
                      color=color, edgecolor="white", linewidth=0.5,
                      error_kw=dict(ecolor="#374151", lw=0.9), label=label)
        for pos, mu, sd, dv in zip(positions, means, stds, divs):
            if dv > 0:
                ax.text(pos, mu + sd + 1.8, f"D:{dv}", ha="center", va="bottom",
                        fontsize=7.2, color="#991B1B", fontweight="bold")

    ax.axhline(10.0, color="#9CA3AF", linestyle=":", linewidth=1.0, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in METHOD_ORDER])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 96)
    ax.set_title("10-Seed Independent Validation (Seeds 45-54, Dir(0.1), Hetero E in {1,5,9}, f=6)", pad=28)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=5, frameon=False)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG / f"fig15_strong_attacks.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig15_strong_attacks.pdf and .png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strong-root", type=Path, required=True,
                        help="Path to archive_strong_attacks directory.")
    args = parser.parse_args()
    strong_src = args.strong_root.resolve()
    OUT_STRONG.mkdir(parents=True, exist_ok=True)
    for fname in ("summary.csv", "runs.csv", "overview.md"):
        src = strong_src / "summaries" / fname
        (OUT_STRONG / fname).write_bytes(src.read_bytes())
    strong_runs = load_csv(OUT_STRONG / "runs.csv")
    strong_summary = load_csv(OUT_STRONG / "summary.csv")
    build_provenance(strong_src)
    build_paired_effects(strong_runs)
    plot_figure(strong_summary)
    print("Strong-attack export complete.")


if __name__ == "__main__":
    main()
