"""Produce one observation per training run, logical stage tables and matched seed contrasts.

Values of Acc, MacroF1 and MinClassRecall are percentages. Differences are percentage points.
10% is the simulator's penalty for divergence. Artificial per-class and F1 scores are excluded.
"""
import sys
from pathlib import Path
from collections import Counter

from scipy.stats import t

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.report_helpers import (DESIGN, METHODS, SCENARIO, archive_tasks, avg, group_by, load_run, metadata,
                                    pairing_id, root_arg, stats, write_csv, write_json)
from scripts.legacy.whitebox import STANDARD, comparison_row, supplemental_report


MIDTERM = ("stage1", "stage2", "stage3_preview")
FIELDS = ("Acc_clean", "Acc_attack", "Delta_atk", "Gap_to_CleanMean", "MinClassRecall",
          "MacroF1", "mean_e_t", "mean_zeta2", "agg_time_ms", "diverged", "malicious_fraction")


def measure(task, run):
    s, test, history = run["summary"], run["final_test"], run["history"]
    diverged = bool(s["diverged"])
    return dict(**metadata(task), pairing=pairing_id(run),
                attackers="|".join(map(str, sorted(run["pairing"]["schedule"]["malicious_ids"]))),
                code_sha256=run.get("run_meta", {}).get("code_sha256"),
                elapsed_seconds=run.get("run_meta", {}).get("elapsed_seconds"),
                Acc_attack=100 * test["acc"], val_acc=100 * run["final_val"]["acc"],
                MinClassRecall=None if diverged else 100 * test["min_class_recall"],
                MacroF1=None if diverged else 100 * test["macro_f1"],
                mean_e_t=s.get("mean_e_t"), mean_zeta2=s.get("mean_zeta2"),
                agg_time_ms=s.get("mean_agg_time_ms"), cum_samples=s.get("cum_samples"),
                diverged=int(diverged), diverged_round=s.get("diverged_round"),
                rounds_observed=len(history),
                malicious_fraction=avg(h.get("active_malicious_frac") for h in history))


def match_refs(rows, tuned=False):
    """Use exact setup matches globally. In midterm tables only, use separately tuned Mean."""
    base = ("cohort", "seed", "pairing") + SCENARIO
    def key(r, cols):
        return tuple(r[k] for k in cols)

    clean_cols = ("seed", "pairing") + DESIGN[:-2]
    mean_cols = base + ("norm_mode", "norm_cap")
    if not tuned:
        mean_cols += ("eta_s", "eta_l")
    else:
        mean_cols += ("purpose", "eta_s_scale")
    clean, means = {}, {}
    for r in rows:
        if r["attack"] == "none" and r["num_malicious"] == 0:
            clean[key(r, clean_cols)] = r
            if r["method"] == "mean":
                means[key(r, mean_cols)] = r

    out = []
    for r in rows:
        c, m = clean.get(key(r, clean_cols)), means.get(key(r, mean_cols))
        out.append(dict(r, clean_id=c["id"] if c else None, clean_mean_id=m["id"] if m else None,
                        Acc_clean=c["Acc_attack"] if c else None,
                        Delta_atk=c["Acc_attack"] - r["Acc_attack"] if c else None,
                        Gap_to_CleanMean=m["Acc_attack"] - r["Acc_attack"] if m else None))
    return out


def grouped(rows, columns):
    result = []
    for key, group in group_by(rows, columns):
        seeds = sorted(r["seed"] for r in group)
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed in {key}")
        result.append(dict(key, n_seeds=len(seeds), seeds="|".join(map(str, seeds)),
                           n_diverged=sum(r["diverged"] for r in group), **stats(group, FIELDS)))
    return result


def pair_effects(rows):
    """Each contrast is method minus standard Krum, matched on seed, learning rates and assignment."""
    metrics = ("Acc_attack", "MinClassRecall", "MacroF1", "Delta_atk")
    match = ("seed", "pairing", "attackers", "cohort", "attack", "num_malicious", "eta_l", "eta_s") + SCENARIO
    pairs = []
    for _, group in group_by(rows, match):
        baseline = [r for r in group if r["method"] == "krum_standard"]
        if len(baseline) != 1:
            continue
        b = baseline[0]
        for r in group:
            if r["id"] == b["id"]:
                continue
            pair = {k: r[k] for k in DESIGN}
            pair.update(seed=r["seed"], id=r["id"], reference_id=b["id"], reference="krum_standard")
            for metric in metrics:
                a, v = r[metric], b[metric]
                pair[metric + "_pp"] = a - v if a is not None and v is not None else None
            pairs.append(pair)

    contrasts = []
    for key, group in group_by(pairs, DESIGN):
        for metric in metrics:
            name = metric + "_pp"
            valid = [r for r in group if r[name] is not None]
            if not valid:
                continue
            desc = stats(valid, (name,))
            n, diff, sd = len(valid), desc[name], desc[name + "_std"]
            lo = hi = None
            complete = key["cohort"] == "validation" and sorted(r["seed"] for r in valid) == list(range(45, 55))
            if complete:
                half = float(t.ppf(0.975, n - 1)) * sd / (n ** 0.5)
                lo, hi = diff - half, diff + half
            contrasts.append(dict(key, reference="krum_standard", metric=metric, n_pairs=n,
                                  seeds="|".join(str(r["seed"]) for r in valid),
                                  delta_pp=diff, sd_pp=sd, ci95_low_pp=lo, ci95_high_pp=hi,
                                  complete_validation=complete))
    return pairs, contrasts


def overview(output, coverage, rows, effects):
    stages, archives = {}, {}
    for entry in coverage:
        archives.setdefault(entry["archive"], Counter())[entry["status"]] += 1
        for stage in entry["stages"].split("|"):
            stages.setdefault((entry["archive"], stage), Counter())[entry["status"]] += 1
    counts = Counter(r["status"] for r in coverage)
    stages_table, archive_table = [], []
    extra = "additional" in archives
    lines = [
        "# 期末实验进度与结果",
        "",
        f"共 {len(coverage)} 个独立配置，已完成 {counts['completed']} 个，"
        f"数值发散 {counts['diverged']} 个，缺少文件 {counts['missing']} 个，"
        f"校验失败 {counts['invalid']} 个。缺少文件的任务可能仍在运行。",
        "",
        "## 各组覆盖情况",
        "",
        "同一次训练可以用于多张表。各组行数相加不代表独立训练次数。",
        "",
        "| 组别 | 计划 | 完成 | 发散 | 缺失 | 无效 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for source, c in archives.items():
        archive_table.append(dict(archive=source, planned=sum(c.values()),
                                  **{k: c[k] for k in ("completed", "diverged", "missing", "invalid")}))
    for (source, stage), c in stages.items():
        stages_table.append(dict(stage=stage, planned=sum(c.values()),
                                 **{k: c[k] for k in ("completed", "diverged", "missing", "invalid")},
                                 archive=source))
    for row in (archive_table if extra else []) + stages_table:
        fields = ("planned", "completed", "diverged", "missing", "invalid")
        lines.append("| " + row.get("stage", row["archive"]) + " | " + " | ".join(str(row[k]) for k in fields) + " |")
    write_csv(output / "stage_coverage.csv", stages_table)
    write_csv(output / "archive_coverage.csv", archive_table)
    lines += [
        "",
        "## 统一学习率下的主要比较",
        "",
        "使用 Dir(0.1)、异质步数、标准归一化和种子 42–44。每格为测试准确率百分数，"
        "括号内为可用种子数。至少有两个种子时报告样本标准差。发散按 10% 计分，"
        "人工填充值不计入召回率和 Macro-F1。空缺用 — 表示。",
        "",
        "| 方法 | 无攻击 | 反向攻击 | 归一化感知复制 | 原始空间复制 |",
        "|---|---:|---:|---:|---:|",
    ]
    main = [r for r in rows if comparison_row(r, "exploratory")]
    for m in STANDARD:
        if m == "norm_clipping" and not extra:
            continue
        cells = [METHODS[m]]
        for attack in ("none", "sign_flip", "whitebox_copy_norm", "whitebox_copy_raw"):
            samples = [r for r in main if r["method"] == m and r["attack"] == attack]
            if not samples:
                cells.append("—")
                continue
            x = stats(samples, ("Acc_attack",))
            sd = f" ± {x['Acc_attack_std']:.2f}" if len(samples) > 1 else ""
            cells.append(f"{x['Acc_attack']:.2f}{sd} ({len(samples)})")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 限幅归一化与标准归一化的配对差值",
              "", "主对照为强偏斜、异质步数、全参与、反向攻击、6 个恶意客户端。"
              "本地学习率 0.05，服务器学习率 1.0，限幅 2.5。正值表示限幅组准确率更高。", ""]
    for cohort, title, total in (("exploratory", "探索组", 3), ("validation", "独立验证组", 10)):
        selected = [r for r in effects if r["cohort"] == cohort and r["method"] == "krum_capped"
                    and r["metric"] == "Acc_attack" and r["attack"] == "sign_flip"
                    and r["partition_type"] == "dirichlet" and r["alpha"] == .1
                    and r["system_mode"] == "hetero" and r["dropout_k"] == 0
                    and r["num_malicious"] == 6 and r["eta_l"] == .05 and r["eta_s"] == 1.
                    and r["norm_cap"] == 2.5]
        if not selected:
            lines.append(f"- {title}尚未形成完整配对。")
            continue
        r = selected[0]
        ci = ""
        if r["complete_validation"]:
            ci = f"，配对均值的 95% t 区间为 [{r['ci95_low_pp']:.2f}, {r['ci95_high_pp']:.2f}] 个百分点"
        lines.append(f"- {title}已有 {r['n_pairs']}/{total} 对，均值差为 {r['delta_pp']:+.2f} 个百分点{ci}。")
    if extra:
        lines.extend(supplemental_report(output, rows))
    lines += ["", "## 数据口径", "",
              "- CSV 中的 Acc、MinClassRecall 和 MacroF1 均为百分数。诊断表中的比例为 0 到 1 的小数。",
              "- 缺席实验从 30 人中无放回抽取 27 人。期望恶意占比为 20%，最大值为 6/27。",
              "- 中期表中的无攻击 Mean 使用各自调参结果。汇总表仅在学习率与归一化均匹配时计算相对 Mean 的差距。",
              "- 未完成的配对只保留已观测结果。独立验证组使用种子 45–54，置信区间未经多重比较校正。"]
    tmp = output / "overview.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(output / "overview.md")


def summarize(root):
    output = root / "summaries"
    entries, coverage, by_stage = [], [], {s: [] for s in MIDTERM}
    for task in archive_tasks(root):
        row = dict(**metadata(task), priority=task["priority"], status="missing", message=None)
        coverage.append(row)
        try:
            run = load_run(root, task)
            if run is None:
                continue
            obs = measure(task, run)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            row.update(status="invalid", message=str(exc))
            continue
        row["status"] = "diverged" if obs["diverged"] else "completed"
        refs = task["refs"]
        if any(ref["stage"] not in ("F8_tune", "F8_eval") for ref in refs):
            entries.append(obs)
        for ref in refs:
            stage = ref["stage"]
            if stage in MIDTERM or stage == "F8_eval":
                by_stage.setdefault(stage, []).append(dict(obs, purpose=ref["purpose"],
                                                          eta_s_scale=ref["eta_s_scale"]))

    observations = match_refs(entries)
    pairs, effects = pair_effects(observations)
    data = {"coverage": coverage, "runs": observations, "summary": grouped(observations, DESIGN),
            "paired_by_seed": pairs, "paired_effects": effects}
    for name, rows in data.items():
        write_csv(output / (name + ".csv"), rows)
    overview(output, coverage, observations, effects)
    write_json(output / "summary.json", data["summary"])
    for stage in ("F9", "F10", "F11"):
        if any(stage in row["stages"].split("|") for row in coverage):
            matches = [r for r in observations if stage in r["stages"].split("|")]
            write_csv(output / stage / "summary.csv", grouped(matches, DESIGN))
    for stage, rows in by_stage.items():
        stats_rows = grouped(match_refs(rows, tuned=True), ("purpose", "eta_s_scale") + DESIGN)
        write_json(output / stage / "summary.json", stats_rows)
        write_csv(output / stage / "summary.csv", stats_rows)
    counts = Counter(row["status"] for row in coverage)
    write_json(output / "coverage.json", dict(counts))
    print(f"{len(coverage)} unique tasks: {dict(counts)}. Tables in {output}")
    return counts


if __name__ == "__main__":
    if summarize(root_arg(__doc__))["invalid"]:
        raise SystemExit("Invalid observations excluded. See summaries/coverage.csv.")
