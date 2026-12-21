"""Export the full ALIE and Min-Max supplement. The shared figures live in reporting."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from scipy import stats


REPO = Path(__file__).resolve().parents[1]
OUT_STRONG = REPO / "results/final/strong_attacks"
OUT_PROV = REPO / "results/final/provenance"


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
    build_provenance(strong_src)
    build_paired_effects(strong_runs)
    print("Strong-attack export complete.")


if __name__ == "__main__":
    main()
