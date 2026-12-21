"""Summarize completed ALIE and Min-Max strong-attack results with full diagnostics."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def mean_std(vals):
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if not vals:
        return None, None, 0
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s, len(vals)


def run_metrics(data):
    cfg = data["config"]
    summ = data["summary"]
    mal = set(data["pairing"]["schedule"]["malicious_ids"])
    div = bool(summ["diverged"])
    acc = 10.0 if div else summ["final_acc"] * 100.0
    minrec = None if div else summ["min_class_recall"] * 100.0
    macrof1 = None if div else summ["macro_f1"] * 100.0
    e_t = summ.get("mean_e_t")
    cos_vals, nr_vals, mal_sel_vals, contam_rnd_vals = [], [], [], []
    h_clip, m_clip = [], []
    for row in data["history"]:
        if row.get("diverged"):
            continue
        d = row.get("diagnostics") or {}
        if d.get("cosine") is not None:
            cos_vals.append(d["cosine"])
        if d.get("norm_ratio") is not None:
            nr_vals.append(d["norm_ratio"])
        if "selected_ids" in d and d["selected_ids"]:
            sel = d["selected_ids"]
            hit = sum(1 for cid in sel if cid in mal)
            mal_sel_vals.append(hit / len(sel))
            contam_rnd_vals.append(1.0 if hit > 0 else 0.0)
        if "norm_clip_factors" in d and "active_ids" in d:
            for cid, fac in zip(d["active_ids"], d["norm_clip_factors"]):
                clipped = 1.0 if fac < 1.0 - 1e-9 else 0.0
                (m_clip if cid in mal else h_clip).append(clipped)
    return dict(
        method=data["run_meta"]["method"],
        attack=cfg["attack"],
        seed=cfg["seed"],
        cohort="exploratory" if cfg["seed"] in (42, 43, 44) else "validation",
        diverged=int(div),
        diverged_round=summ.get("diverged_round"),
        acc=acc, minrec=minrec, macrof1=macrof1, e_t=e_t,
        cos=statistics.mean(cos_vals) if cos_vals else None,
        norm_ratio=statistics.mean(nr_vals) if nr_vals else None,
        mal_sel=statistics.mean(mal_sel_vals) if mal_sel_vals else None,
        contam_rnd=statistics.mean(contam_rnd_vals) if contam_rnd_vals else None,
        honest_clip=statistics.mean(h_clip) * 100.0 if h_clip else None,
        mal_clip=statistics.mean(m_clip) * 100.0 if m_clip else None,
    )


def fmt(v, digits=2):
    return "—" if v is None else f"{v:.{digits}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads((a.root / "manifest.json").read_bytes())
    raw_dir = a.root / "raw_results"
    per_run = []
    missing = 0
    for t in manifest["tasks"]:
        path = raw_dir / (t["id"] + ".json")
        if not path.is_file():
            missing += 1
            continue
        per_run.append(run_metrics(json.loads(path.read_bytes())))
    out_dir = a.root / "summaries"
    out_dir.mkdir(parents=True, exist_ok=True)
    if per_run:
        with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_run[0].keys()))
            w.writeheader()
            w.writerows(per_run)

    methods = [
        "mean", "median", "krum_standard", "krum_capped", "bulyan",
        "bucket_median", "bucket_krum", "centered_clipping", "momentum_krum", "norm_clipping",
    ]
    summary_rows = []
    lines = [f"# Strong Attacks Summary (ALIE & Min-Max)\n",
             f"Completed: {len(per_run)} / {len(manifest['tasks'])}, Missing: {missing}\n"]
    for cohort in ("validation", "exploratory"):
        lines.append(f"\n## Cohort: {cohort}\n")
        for attack in ("alie", "min_max"):
            lines.append(f"\n### Attack: {attack}\n")
            lines.append("| Method | n | Div | Acc (%) | Std | MinRec (%) | MacroF1 (%) | e_t | cos | norm_r | mal_sel | contam_rnd |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in methods:
                sub = [r for r in per_run if r["cohort"] == cohort and r["attack"] == attack and r["method"] == m]
                if not sub:
                    continue
                acc_m, acc_s, n = mean_std([r["acc"] for r in sub])
                mr_m, _, _ = mean_std([r["minrec"] for r in sub])
                f1_m, _, _ = mean_std([r["macrof1"] for r in sub])
                et_m, _, _ = mean_std([r["e_t"] for r in sub])
                co_m, _, _ = mean_std([r["cos"] for r in sub])
                nr_m, _, _ = mean_std([r["norm_ratio"] for r in sub])
                ms_m, _, _ = mean_std([r["mal_sel"] for r in sub])
                cr_m, _, _ = mean_std([r["contam_rnd"] for r in sub])
                hc_m, _, _ = mean_std([r["honest_clip"] for r in sub])
                mc_m, _, _ = mean_std([r["mal_clip"] for r in sub])
                div_cnt = sum(r["diverged"] for r in sub)
                row = dict(
                    cohort=cohort, attack=attack, method=m, n=n, diverged=div_cnt,
                    Acc=acc_m, Acc_std=acc_s, MinRec=mr_m, MacroF1=f1_m,
                    e_t=et_m, cos=co_m, norm_ratio=nr_m, mal_sel=ms_m,
                    contam_rnd=cr_m, honest_clip=hc_m, mal_clip=mc_m,
                )
                summary_rows.append(row)
                lines.append(
                    f"| {m} | {n} | {div_cnt} | {fmt(acc_m)} | {fmt(acc_s)} | {fmt(mr_m)} | {fmt(f1_m)} | "
                    f"{fmt(et_m)} | {fmt(co_m)} | {fmt(nr_m)} | {fmt(ms_m)} | {fmt(cr_m)} |"
                )
    if summary_rows:
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    (out_dir / "overview.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
