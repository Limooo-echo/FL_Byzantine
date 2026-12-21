"""Summarize honest clients' actual participation, candidate selection and coordinate use.

All rates within a run are descriptive. Use seeds, not clients, coordinates or rounds,
as the replication unit. Selection measures are undefined for coordinate Median and Mean.
"""
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata

from scripts.report_helpers import (DESIGN, METHODS, archive_tasks, avg, group_by, load_run, metadata,
                                    root_arg, stats, write_csv)
from scripts.legacy.whitebox import CONDITIONS


def ratio(a, b):
    return float(a / b) if b else None


def class_association(rows, field):
    """Descriptive within-run rank correlation across labels. No independence test on ten labels."""
    observed = [(r[field], r["recall"]) for r in rows if r[field] is not None and r["recall"] is not None]
    if len(observed) < 2:
        return None
    x, y = np.asarray(observed).T
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def profile(task, run):
    schedule = run["pairing"]["schedule"]
    steps = np.asarray(schedule["local_steps"])
    malicious = np.isin(np.arange(len(steps)), schedule["malicious_ids"])
    honest = np.flatnonzero(~malicious)
    counts = np.asarray(run["partition"]["label_counts"], dtype=float)
    if len(counts) != len(steps) or np.any(counts.sum(axis=1) <= 0):
        raise ValueError("Missing client or invalid label distribution")
    prop = counts / counts.sum(axis=1, keepdims=True)
    kl = (prop * np.log(np.maximum(prop, 1e-30) * prop.shape[1])).sum(axis=1)
    dominance = prop.max(axis=1)
    # Use training data only. ID provides a deterministic tie break within a seed.
    groups = {("steps", int(s)): honest[steps[honest] == s] for s in np.unique(steps)}
    for feature, x in (("dominance", dominance), ("kl", kl)):
        ranked = honest[np.argsort(x[honest], kind="stable")]
        for name, group in zip(("low", "mid", "high"), np.array_split(ranked, 3)):
            groups[feature, name] = group

    tag = metadata(task)
    acc = defaultdict(lambda: np.zeros(len(steps)))
    sums, shadow = defaultdict(list), defaultdict(Counter)
    selected_bias, participant_mix, bulyan_bias = [], [], []
    malicious_hist, target_hist, winners = Counter(), Counter(), Counter()
    clip_n, clipped = Counter(), Counter()
    target_rows = []
    valid, no_honest, contaminated, total_slots, malicious_slots = 0, 0, 0, 0, 0
    for h in run["history"]:
        d = h.get("diagnostics", {})
        active = np.asarray(schedule["participants"][h["round"] - 1], dtype=int)
        if d.get("active_ids", active.tolist()) != active.tolist():
            raise ValueError("Active clients differ from the recorded schedule")
        f = int(malicious[active].sum())
        malicious_hist[f] += 1
        sums["active_malicious_frac"].append(f / len(active))
        if h["diverged"]:
            continue
        clients = active[~malicious[active]]
        if "norm_clip_factors" in d:
            factors = np.asarray(d["norm_clip_factors"], dtype=float)
            if (factors.shape != active.shape or not np.isfinite(factors).all()
                    or (factors < 0).any() or (factors > 1).any()):
                raise ValueError("Invalid norm clipping factors for active clients")
            for group, mask in (("honest", ~malicious[active]), ("malicious", malicious[active])):
                clip_n[group] += int(mask.sum())
                clipped[group] += int((factors[mask] < 1.).sum())
        if h.get("attack_target_client") is not None:
            target = h["attack_target_client"]
            target_hist[int(steps[target])] += 1
            factors = d.get("copy_factors", [])
            target_rows.append(dict(id=tag["id"], round=h["round"], target_id=target,
                                    target_steps=int(steps[target]), target_raw_norm=d.get("target_raw_norm"),
                                    target_input_norm=d.get("target_input_norm"),
                                    mean_factor=avg(factors), max_factor=max(factors, default=None)))
        if not d.get("selected_ids"):
            continue
        chosen = np.asarray(d["selected_ids"], dtype=int)
        if len(np.unique(chosen)) != len(chosen) or not np.isin(chosen, active).all():
            raise ValueError("Invalid global client IDs in selection")
        selected = chosen[~malicious[chosen]]
        valid += 1
        contaminated += int(len(selected) != len(chosen))
        total_slots += len(chosen)
        malicious_slots += len(chosen) - len(selected)
        acc["active"][clients] += 1
        acc["chosen"][selected] += 1
        acc["expected"][clients] += len(selected) / len(clients)
        if len(selected):
            participant_mix.append(prop[clients].mean(axis=0))
            selected_bias.append(prop[selected].mean(axis=0) - participant_mix[-1])
        else:
            no_honest += 1
        for name in ("input_norms", "raw_norms", "krum_scores"):
            values = d.get(name)
            if values is not None and len(values) == len(active):
                for cid, value in zip(active, values):
                    if not malicious[cid] and value is not None:
                        acc[name][cid] += value
                        acc[name + "_n"][cid] += 1
        if "bulyan_coordinate_counts" in d:
            fraction = np.asarray(d["bulyan_coordinate_counts"], dtype=float) / d["coordinate_dim"]
            if len(fraction) != len(active):
                raise ValueError("Expected coordinate counts aligned to active participants")
            acc["retain"][active] += fraction
            weights = fraction[~malicious[active]]
            if weights.sum() > 0:
                bulyan_bias.append(np.average(prop[clients], axis=0, weights=weights) - prop[clients].mean(axis=0))
        for mode, cid in d.get("counterfactual_krum", {}).items():
            key = "malicious" if malicious[cid] else str(steps[cid])
            shadow[mode][key] += 1
            winners[mode] += int(cid == chosen[0])

    rows = defaultdict(list)
    has_coords = "retain" in acc
    for cid in range(len(steps)):
        # Only honest clients are exposed in the selection-rate analysis.
        eligible = bool(valid and not malicious[cid])
        selected_n = int(acc["chosen"][cid]) if eligible else None
        exposure = int(acc["active"][cid]) if eligible else None
        rows["by_client"].append(dict(
            id=tag["id"], client_id=cid, malicious=bool(malicious[cid]), steps=int(steps[cid]),
            dominance=float(dominance[cid]), kl=float(kl[cid]), exposure=exposure, selected=selected_n,
            selection_rate=ratio(selected_n, exposure),
            coord_given_candidate=ratio(acc["retain"][cid], selected_n) if has_coords else None,
            coord_unconditional=ratio(acc["retain"][cid], exposure) if has_coords else None,
            **{f"p_{label}": float(x) for label, x in enumerate(prop[cid])}))
    if valid:
        for (feature, level), ids in groups.items():
            active_n, hits = (int(acc[k][ids].sum()) for k in ("active", "chosen"))
            expected = float(acc["expected"][ids].sum())
            norms = {field: ratio(acc[field][ids].sum(), acc[field + "_n"][ids].sum())
                     for field in ("input_norms", "raw_norms", "krum_scores")}
            rows["by_group"].append(dict(
                **tag, grouping=feature, level=level, n_clients=len(ids), exposure=active_n,
                selected=hits, selection_rate=ratio(hits, active_n), expected_hits=expected,
                excess_rate=ratio(hits - expected, active_n),
                selected_share=ratio(hits, acc["chosen"].sum()),
                participation_share=ratio(active_n, acc["active"].sum()),
                coord_given_candidate=ratio(acc["retain"][ids].sum(), hits) if has_coords else None,
                coord_unconditional=ratio(acc["retain"][ids].sum(), active_n) if has_coords else None,
                dominance=avg(dominance[ids]), kl=avg(kl[ids]), **norms))

    def mix(records, c):
        return float(np.mean(records, axis=0)[c]) if records else None

    for c in range(prop.shape[1]):
        recall = None if run["summary"]["diverged"] else run["final_test"]["per_class_recall"][c]
        rows["by_class"].append(dict(
            **tag, label=c, honest_selection_rounds=len(selected_bias), recall=recall,
            honest_mix=mix(participant_mix, c), selection_bias=mix(selected_bias, c),
            coord_bias=mix(bulyan_bias, c), coord_rounds=len(bulyan_bias)))
    for mode, dist in shadow.items():
        rows["shadow"].append(dict(**tag, counterfactual=mode, n=sum(dist.values()),
                                   same_winner=winners[mode], selected_malicious=dist["malicious"],
                                   **{f"selected_E{s}": dist[str(s)] for s in (1, 5, 9)}))
    rows["attack_targets"] = target_rows
    known = ("cosine", "norm_ratio", "clean_bucket_count", "contaminated_bucket_count",
             "honest_input_dispersion", "clean_bucket_dispersion", "clip_radius")
    for field in known:
        sums[field] = [h.get("diagnostics", {}).get(field) for h in run["history"] if not h["diverged"]]
    rows["by_run"].append(dict(
        **tag, n_selection_rounds=valid, no_honest_rounds=no_honest,
        contaminated_round_rate=ratio(contaminated, valid), malicious_selection_share=ratio(malicious_slots, total_slots),
        selection_bias_recall_rho=class_association(rows["by_class"], "selection_bias"),
        coord_bias_recall_rho=class_association(rows["by_class"], "coord_bias"),
        honest_clip_total=clip_n["honest"], malicious_clip_total=clip_n["malicious"],
        honest_clipped=clipped["honest"], malicious_clipped=clipped["malicious"],
        honest_clip_share=ratio(clipped["honest"], clip_n["honest"]),
        malicious_clip_share=ratio(clipped["malicious"], clip_n["malicious"]),
        actual_max_malicious_frac=max(sums["active_malicious_frac"]),
        **{k: avg(v) for k, v in sums.items()},
        **{f"rounds_f{f}": malicious_hist[f] for f in range(task["config"]["byzantine_bound"] + 1)},
        **{f"copy_target_E{i}": target_hist[i] for i in (1, 5, 9)}))
    return rows


def seed_averages(rows, extra, fields):
    """Give every seed equal weight regardless of observed rounds and eligible clients."""
    out = []
    for key, group in group_by(rows, DESIGN + extra):
        seeds = sorted(r["seed"] for r in group)
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Multiple diagnostic observations for one seed in {key}")
        out.append(dict(key, seeds="|".join(map(str, seeds)), n_seeds=len(seeds),
                        **stats(group, fields)))
    return out


def mechanism_report(path, tables):
    """Small companion to the per-client and per-class machine-readable tables."""
    def cell(values, scale=100):
        valid = [v for v in values if v is not None]
        return f"{scale * avg(valid):.2f} ({len(valid)})" if valid else "—"

    lines = ["# 入选与类别诊断", "",
             "各格先在种子内计算，再对有效种子等权平均。括号内是种子数。— 表示尚无可用结果。",
             "", "## 异质步数下的 Krum 选择", "",
             "本地学习率固定为 0.05。入选率为同组诚实入选人次除以同组诚实参训人次，单位为 %。"
             "最后一列为 Krum 选中恶意客户端的轮次占比。", "",
             "| 条件 | 方法 | 1 步 | 5 步 | 9 步 | 恶意入选 |", "|---|---|---:|---:|---:|---:|"]
    group = tables["by_group"]
    runs = tables["by_run"]
    for attack, title in (("none", "无攻击"), ("sign_flip", "反向攻击")):
        for m in ("krum_raw", "krum_standard", "krum_capped"):
            def matches(r):
                return "A" in r["stages"].split("|") and r["method"] == m and r["attack"] == attack

            entries = [r for r in group if matches(r) and r["grouping"] == "steps"]
            cells = [cell(r["selection_rate"] for r in entries if r["level"] == step) for step in (1, 5, 9)]
            cells.append(cell(r["malicious_selection_share"] for r in runs if matches(r)))
            lines.append("| " + " | ".join([title, METHODS[m]] + cells) + " |")
    lines.extend(["", "## 标签集中度与类别召回", "",
                  "同质 5 步，按训练集最大类别占比将诚实客户端分为三组。"
                  "Krum 统计最终选择，Bulyan 统计第一阶段候选。最后一列为各类别的入选代表性偏差与"
                  "召回率在种子内的 Spearman 相关系数均值，仅用于描述。", "",
                  "| 条件 | 方法 | 低集中 (%) | 中集中 (%) | 高集中 (%) | ρ |", "|---|---|---:|---:|---:|---:|"])
    for stage, attack, title in (("E", "none", "IID 无攻击"), ("B", "none", "强偏斜无攻击"),
                                 ("B", "sign_flip", "强偏斜反向攻击")):
        for m in ("krum_raw", "bulyan"):
            def matches(r):
                return stage in r["stages"].split("|") and r["method"] == m and r["attack"] == attack

            entries = [r for r in group if matches(r) and r["grouping"] == "dominance"]
            cells = [cell(r["selection_rate"] for r in entries if r["level"] == k) for k in ("low", "mid", "high")]
            cells.append(cell((r["selection_bias_recall_rho"] for r in runs if matches(r)), 1))
            lines.append("| " + " | ".join([title, METHODS[m]] + cells) + " |")
    lines.extend(["", "仅将实际参与的诚实客户端计入机会分母。没有诚实客户端入选的轮次无法计算类别偏差。"
                  "发散时排除人工填充的召回率。Bulyan 的逐坐标保留比例另见 by_group.csv。"])
    norm = [r for r in runs if "F10" in r["stages"].split("|") and r["clip_radius_scale"] == 1]
    if norm:
        lines.extend(["", "## 固定半径下的范数裁剪比例", "",
                      "只计入有裁剪记录的实际参训人次，以缩放因子小于 1 判定为被裁剪。两组各自使用对应分母。"
                      "敏感性分析的其他半径不并入此表。", "",
                      "| 种子 | 条件 | 诚实客户端 (%) | 恶意客户端 (%) |", "|---|---|---:|---:|"])
        for cohort, name in (("exploratory", "42–44"), ("validation", "45–54")):
            for attack in CONDITIONS:
                seq = [r for r in norm if r["cohort"] == cohort and r["attack"] == attack]
                cells = [cell(r[k] for r in seq) for k in ("honest_clip_share", "malicious_clip_share")]
                lines.append("| " + " | ".join([name, attack] + cells) + " |")
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


def analyze(root):
    tables = {key: [] for key in ("by_client", "by_group", "by_class", "by_run", "shadow", "attack_targets")}
    for task in archive_tasks(root):
        if all(ref["stage"] == "F8_tune" for ref in task["refs"]):
            continue
        run = load_run(root, task)
        if run is None:
            continue
        for key, rows in profile(task, run).items():
            tables[key].extend(rows)
    for key, rows in tables.items():
        write_csv(root / "diagnostics" / (key + ".csv"), rows)
    outputs = {
        "by_group": (("grouping", "level"), ("selection_rate", "excess_rate", "selected_share",
                                            "participation_share", "coord_given_candidate",
                                            "coord_unconditional", "input_norms", "raw_norms", "krum_scores")),
        "by_class": (("label",), ("recall", "selection_bias", "coord_bias")),
        "by_run": ((), ("contaminated_round_rate", "malicious_selection_share", "active_malicious_frac",
                        "selection_bias_recall_rho", "coord_bias_recall_rho",
                        "honest_clip_share", "malicious_clip_share",
                        "norm_ratio", "cosine", "clean_bucket_count", "contaminated_bucket_count",
                        "honest_input_dispersion", "clean_bucket_dispersion", "clip_radius")),
    }
    for key, (extra, metrics) in outputs.items():
        values = seed_averages(tables[key], extra, metrics)
        write_csv(root / "diagnostics" / (key + "_summary.csv"), values)
    mechanism_report(root / "diagnostics" / "overview.md", tables)
    print(f"Diagnostic tables for {len(tables['by_run'])} runs in {root / 'diagnostics'}")


if __name__ == "__main__":
    analyze(root_arg(__doc__))
