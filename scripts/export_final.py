"""Verify the full experiment and export only tables, provenance and plots for the course repo."""
import argparse
from collections import Counter
import csv
from math import comb
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.report_helpers import METHODS, archive_tasks, load_run, read_json, write_csv, write_json
from scripts.summarize_results import match_refs, measure
from scripts.verify_archive import verify
from scripts.whitebox import comparison_row, CONDITIONS, STANDARD


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def attendance(root, runs):
    """Show both the planned attendance process and effective rounds after early stopping."""
    observed, scheduled = Counter(), {}
    for r in runs:
        if r["dropout_k"] != "3" or r["num_malicious"] != "6":
            continue
        run = read_json(root / "raw_results" / (r["id"] + ".json"))
        schedule = run["pairing"]["schedule"]
        bad = set(schedule["malicious_ids"])
        counts = tuple(len(bad.intersection(x)) for x in schedule["participants"])
        if counts != scheduled.setdefault(r["seed"], counts):
            raise ValueError("Inconsistent seed-level participation schedule")
        observed.update(counts[:len(run["history"])])
    by_seed = Counter(n for schedule in scheduled.values() for n in schedule)
    return [dict(malicious=n, participating=27, malicious_share=n/27,
                 probability=comb(6,n)*comb(24,27-n)/comb(30,27),
                 scheduled_once_per_seed=by_seed[n], executed_across_runs=observed[n])
            for n in range(3,7)]


def check_pairs(runs):
    validation = [r for r in runs if comparison_row(r, "validation")]
    for seed in range(45,55):
        rows = [r for r in validation if int(r["seed"]) == seed]
        expected = Counter((m,a) for m in STANDARD for a in CONDITIONS)
        if Counter((r["method"],r["attack"]) for r in rows) != expected:
            raise ValueError(f"Missing or repeated validation conditions, seed {seed}")
        if len({r["pairing"] for r in rows}) != 1 or len({r["attackers"] for r in rows if r["attack"] != "none"}) != 1:
            raise ValueError(f"Assignments differ for seed {seed}")
        if not all(r["clean_id"] and r["clean_mean_id"] for r in rows):
            raise ValueError(f"Missing control for seed {seed}")


def export(root, out):
    primary, supplemental = root, root / "additional"
    snapshots = [verify(p, require_complete=True) for p in (primary, supplemental)]
    summaries = root / "summaries"
    runs = table(summaries / "runs.csv")
    checks = [read_json(p / "checksums.json") for p in (primary, supplemental)]
    if [s["verified"] for s in snapshots] != [871,236]:
        raise ValueError("Use a complete main + follow-up archive")
    all_ids = set(checks[0]) | set(checks[1])
    coverage = table(summaries / "coverage.csv")
    if (len(all_ids) != 1107 or len(coverage) != 1107 or {r["id"] for r in coverage} != all_ids or
            any(r["status"] not in ("completed","diverged") for r in coverage)):
        raise ValueError("Stale or overlapping result tables")
    # F8 has 20 new tuning records, four reused main controls and 48 separate evaluations.
    main_ids = {r["id"] for r in coverage if r["stages"] not in ("F8_tune", "F8_eval")}
    if len(runs) != 1039 or {r["id"] for r in runs} != main_ids:
        raise ValueError("Inconsistent separation of F8 from the common-rate tables")
    check_pairs(runs)
    for name, n in (("whitebox_pairs",117), ("norm_clip_pairs",156), ("midterm_deltas",124)):
        rows = table(summaries / (name+".csv"))
        if len(rows) != n or any(r.get("matched", "True") != "True" for r in rows):
            raise ValueError("Incomplete table: " + name)
    figs = read_json(root / "figures/index.json")
    if len(figs) != 14 or set(figs.values()) != {"rendered"}:
        raise ValueError("Regenerate final figures before exporting")

    def copy(name):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, out / name)

    for name in ("overview.md", "midterm_reproduction.md", "midterm_deltas.csv", "runs.csv", "coverage.csv",
                 "paired_effects.csv", "paired_by_seed.csv", "stage_coverage.csv", "archive_coverage.csv",
                 "summary.csv", "norm_clip_effects.csv", "norm_clip_pairs.csv",
                 "whitebox_effects.csv", "whitebox_pairs.csv"):
        copy("summaries/" + name)
    for name in ("stage1", "stage2", "stage3_preview", "F8_eval", "F9", "F10", "F11"):
        copy("summaries/" + name + "/summary.csv")
    grid, frozen = [], []
    for t in archive_tasks(root):
        stages = {ref["stage"] for ref in t["refs"]}
        if "F8_tune" in stages:
            row = measure(t, load_run(root,t))
            grid.append({k:row[k] for k in ("id","seed","method","eta_l","eta_s","val_acc","diverged")})
        if "F8_eval" in stages:
            frozen.append(measure(t, load_run(root,t)))
    if len(grid) != 24 or len(frozen) != 48:
        raise ValueError("Incomplete extra grid or frozen evaluation")
    write_csv(out / "summaries/F8_tune/validation.csv", grid)
    write_csv(out / "summaries/F8_eval/runs.csv", match_refs(frozen))
    for name in ("overview.md", "by_class_summary.csv", "by_run_summary.csv", "by_group_summary.csv", "shadow.csv"):
        copy("diagnostics/" + name)
    for name in figs:
        copy("figures/" + name + ".pdf")
        if name[:5] in ("fig04", "fig05", "fig13", "fig14"):
            copy("figures/" + name + ".png")
    timings = [r for p in (primary,supplemental) for r in table(p / "summaries/benchmark_aggregation.csv")]
    if Counter(r["method"] for r in timings) != Counter({m:2 for m in METHODS}):
        raise ValueError("Missing independent benchmark")
    write_csv(out / "summaries/benchmark_aggregation.csv", timings)
    write_csv(out / "diagnostics/dropout.csv", attendance(root,runs))
    for label,p,s in zip(("base","additional"), (primary,supplemental), snapshots):
        env = read_json(p / "environment.json")
        s["environment"] = {key:env[key] for key in ("code_sha256","files","data","python","torch","numpy","scipy","cuda","gpu")}
        s["source_sha256"] = read_json(p / "manifest.json")["source_sha256"]
        write_json(out / "provenance" / (label + ".json"), s)
    write_json(out / "provenance/validation_choices.json", read_json(root/"manifest.json")["F8_winners"])
    write_json(out / "provenance/norm_calibration.json", read_json(supplemental/"manifest.json")["calibration"])
    write_json(out / "provenance/concurrency.json", read_json(root/"benchmark_gpu.json")["results"])
    print("Verified 1,107 distinct runs, 10 paired validation seeds and 14 figures.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.root.resolve() == args.out.resolve():
        p.error("Choose a separate destination for the compact export.")
    export(args.root, args.out)
