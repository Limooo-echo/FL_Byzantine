"""Seed-paired comparisons across captures. No raw result is rewritten."""
from statistics import mean, stdev

from scipy.stats import t

from scripts.report_helpers import DESIGN, METHODS, SCENARIO, group_by, write_csv

STANDARD = tuple(m for m in METHODS if m not in ("krum_raw", "krum_capped"))
COPY_NORM, COPY_RAW = "whitebox_copy_norm", "whitebox_copy_raw"
CONDITIONS = ("none", "sign_flip", COPY_NORM, COPY_RAW)
COHORTS = {"exploratory": range(42, 45), "validation": range(45, 55)}


def comparison_row(row, cohort):
    """Accept both CSV and numeric rows. Do not pool F11 or F8 with primary results."""
    if row["cohort"] != cohort or int(row["seed"]) not in COHORTS[cohort]:
        return False
    if (row["method"] not in STANDARD or row["norm_mode"] != "standard" or
            row["system_mode"] != "hetero" or row["partition_type"] != "dirichlet" or
            float(row["alpha"]) != .1 or int(row["dropout_k"]) != 0 or
            float(row["eta_l"]) != .05 or float(row["eta_s"]) != 1 or
            float(row["clip_radius_scale"]) != 1 or row["attack"] not in CONDITIONS or
            int(row["num_malicious"]) != (0 if row["attack"] == "none" else 6)):
        return False
    stages = row["stages"].split("|")
    if row["method"] == "norm_clipping":
        return "F10" in stages
    if cohort == "exploratory":
        return "main" in stages
    expected = "F9" if row["attack"] in (COPY_NORM, COPY_RAW) else "F2"
    return expected in stages


def paired_stats(pairs, cohort):
    seeds = sorted(r["seed"] for r in pairs)
    if len(set(seeds)) != len(seeds):
        raise ValueError("More than one contrast per seed")
    ds = [r["delta_pp"] for r in pairs]
    n = len(ds)
    paired_mean = mean(ds) if ds else None
    sd = stdev(ds) if n > 1 else None
    lo = hi = None
    complete = seeds == list(COHORTS[cohort])
    if complete and cohort == "validation":
        half = float(t.ppf(.975, n - 1)) * sd / n**.5
        lo, hi = paired_mean - half, paired_mean + half
    return dict(cohort=cohort, n_pairs=n, seeds="|".join(map(str, seeds)), complete=complete,
                delta_pp=paired_mean, sd_pp=sd, ci95_low_pp=lo, ci95_high_pp=hi)


def comparisons(rows):
    """Compute protocol and method contrasts only for identical schedules and attack rosters."""
    protocol_pairs, effects, clip_pairs, clip_effects = [], [], [], []
    for cohort in COHORTS:
        primary = [r for r in rows if comparison_row(r, cohort)]
        key = ("seed", "pairing", "attackers")
        copies = [r for r in primary if r["attack"] in (COPY_NORM, COPY_RAW)]
        for _, group in group_by(copies, key + DESIGN[:-2] + ("num_malicious",)):
            sides = {r["attack"]: r for r in group}
            if set(sides) != {COPY_NORM, COPY_RAW}:
                continue
            norm, raw = sides[COPY_NORM], sides[COPY_RAW]
            protocol_pairs.append(dict(
                cohort=cohort, method=norm["method"], seed=norm["seed"],
                copy_norm_id=norm["id"], copy_raw_id=raw["id"], clean_id=norm["clean_id"],
                copy_norm_acc=norm["Acc_attack"], copy_raw_acc=raw["Acc_attack"],
                delta_pp=norm["Acc_attack"] - raw["Acc_attack"],
                copy_norm_diverged=norm["diverged"], copy_raw_diverged=raw["diverged"]))
        for m in STANDARD:
            pairs = [p for p in protocol_pairs if p["cohort"] == cohort and p["method"] == m]
            effects.append(dict(method=m, contrast="copy_norm - copy_raw",
                                copy_norm_diverged=sum(p["copy_norm_diverged"] for p in pairs),
                                copy_raw_diverged=sum(p["copy_raw_diverged"] for p in pairs),
                                copy_norm_acc=mean(p["copy_norm_acc"] for p in pairs) if pairs else None,
                                copy_raw_acc=mean(p["copy_raw_acc"] for p in pairs) if pairs else None,
                                **paired_stats(pairs, cohort)))

        refs = ("mean", "centered_clipping", "krum_standard")
        for _, group in group_by(primary, key + SCENARIO + ("attack", "num_malicious")):
            side = {r["method"]: r for r in group}
            if "norm_clipping" not in side:
                continue
            n = side["norm_clipping"]
            for ref in refs:
                if ref in side:
                    clip_pairs.append(dict(cohort=cohort, seed=n["seed"], attack=n["attack"], reference=ref,
                                           id=n["id"], reference_id=side[ref]["id"],
                                           clip_acc=n["Acc_attack"], reference_acc=side[ref]["Acc_attack"],
                                           clip_diverged=n["diverged"], reference_diverged=side[ref]["diverged"],
                                           delta_pp=n["Acc_attack"] - side[ref]["Acc_attack"]))
        for ref in refs:
            for attack in CONDITIONS:
                pairs = [p for p in clip_pairs if p["cohort"] == cohort
                         and p["attack"] == attack and p["reference"] == ref]
                clip_effects.append(dict(method="norm_clipping", reference=ref, attack=attack,
                                         clip_diverged=sum(p["clip_diverged"] for p in pairs),
                                         reference_diverged=sum(p["reference_diverged"] for p in pairs),
                                         clip_acc=mean(p["clip_acc"] for p in pairs) if pairs else None,
                                         reference_acc=mean(p["reference_acc"] for p in pairs) if pairs else None,
                                         **paired_stats(pairs, cohort)))
    return {"whitebox_pairs": protocol_pairs, "whitebox_effects": effects,
            "norm_clip_pairs": clip_pairs, "norm_clip_effects": clip_effects}


def supplemental_report(output, rows):
    tables = comparisons(rows)
    for name, data in tables.items():
        write_csv(output / (name + ".csv"), data)

    def value(x):
        return "—" if x is None else f"{x:.2f}"

    lines = ["", "## 独立验证组的白盒复制比较", "",
             "种子 45–54 在两种复制协议下配对。下表给出每种方法在两边都有记录的相同种子上的测试准确率均值。"
             "差值为归一化感知复制减原始空间复制，正值表示前者的准确率更高。"
             "满 10 对时报告未校正的 95% 配对 t 区间。", "",
             "| 方法 | 有效对数 | 归一化感知 (%) | 原始空间 (%) | 差值 (百分点) | 95% 区间 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in tables["whitebox_effects"]:
        if r["cohort"] == "validation":
            ci = f"[{r['ci95_low_pp']:.2f}, {r['ci95_high_pp']:.2f}]" if r["complete"] else "—"
            lines.append(f"| {METHODS[r['method']]} | {r['n_pairs']} | {value(r['copy_norm_acc'])} | "
                         f"{value(r['copy_raw_acc'])} | {value(r['delta_pp'])} | {ci} |")
    lines += ["", "## 课程基线与中心裁剪的独立验证", "",
              "正差值表示固定半径范数裁剪得分更高。发散按 10% 计分，发散次数按两列方法的顺序给出。", "",
              "| 条件 | 范数裁剪 (%) | 中心裁剪 (%) | 配对差 (百分点) | 95% 区间 | 发散次数 | 配对数 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    labels = dict(zip(CONDITIONS, ("无攻击", "反向攻击", "归一化感知复制", "原始空间复制")))
    for r in tables["norm_clip_effects"]:
        if r["cohort"] == "validation" and r["reference"] == "centered_clipping":
            ci = f"[{r['ci95_low_pp']:.2f}, {r['ci95_high_pp']:.2f}]" if r["complete"] else "—"
            lines.append(f"| {labels[r['attack']]} | {value(r['clip_acc'])} | {value(r['reference_acc'])} | "
                         f"{value(r['delta_pp'])} | {ci} | {r['clip_diverged']} / {r['reference_diverged']} | {r['n_pairs']} |")
    lines += ["", "范数裁剪的固定半径 0.3332323431968689 来自种子 42 无攻击 Mean 的 3000 个"
              "标准归一化更新范数的中位数。0.5 倍和 2 倍半径仅用于敏感性分析。"
              "与 Mean、中心裁剪和标准 Krum 的配对准确率差见 norm_clip_effects.csv。"]
    return lines
