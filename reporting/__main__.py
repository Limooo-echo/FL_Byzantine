"""Rebuild the current report from immutable training records."""
import argparse
from pathlib import Path

from scripts.report_helpers import write_csv, write_json
from .analysis import collect, describe, contrasts
from .design import SEEDS, design_cells
from .figures import render


def build(root, out):
    cells, controls, audit = collect(root)
    summary = describe(cells)
    effects = contrasts(cells)
    runs = [cells[key][s] for key in design_cells() for s in SEEDS]
    tables = out / "tables"
    write_csv(tables / "runs.csv", runs)
    write_csv(tables / "summary.csv", list(summary.values()))
    write_csv(tables / "paired.csv", list(effects.values()))
    write_csv(tables / "heterogeneity.csv", controls)
    write_json(tables / "sources.json", audit)
    render(out / "figures", summary, effects, controls)
    print(f"{sum(a['verified'] for a in audit.values())} verified, {len(runs)} validation runs, "
          f"{len(controls)} homogeneous controls. Output: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Parent archive containing all three batches")
    parser.add_argument("--out", type=Path, default=Path("results/final"))
    args = parser.parse_args()
    build(args.root.resolve(), args.out.resolve())
