"""Compare the original exported midterm rows against the new, fully paired cohort."""
from pathlib import Path
from statistics import mean, median
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.report_helpers import read_json, write_csv, root_arg

REPO = Path(__file__).resolve().parents[1]
KEY = ("partition_type", "alpha", "system_mode", "step_norm", "dropout_k", "purpose",
       "eta_s_scale", "aggregator", "attack", "num_malicious")
METRICS = ("Acc_attack", "Acc_clean", "Delta_atk", "Gap_to_CleanMean", "MinClassRecall",
           "diverged", "mean_e_t", "mean_zeta2")


def comparison(root):
    rows = []
    output = root / "summaries"
    lines = ["# 中期实验复算核对", "",
             "旧值来自原机导出的三阶段汇总表，新值来自本次训练。两批结果分开保存。"
             "原始逐轮日志不可用，无法定位跨环境数值差异首次出现的轮次。", "",
             "同一条件只有在新旧表都覆盖种子 42、43、44 且存在匹配的无攻击对照时才计算差值。"
             "准确率用百分数，差值用百分点。发散按 10% 计入，人工填充的召回率不参与比较。", "",
             "| 阶段 | 已配齐的表格行 | 平均绝对差 | 绝对差中位数 | 最大绝对差 |",
             "|---|---:|---:|---:|---:|"]
    def key(r):
        return tuple(r[k] for k in KEY)
    for stage in ("stage1", "stage2", "stage3_preview"):
        original = read_json(REPO / "results" / stage / "summary.json")
        replica = read_json(output / stage / "summary.json")
        new = {key(r):r for r in replica}
        if len(new) != len(replica) or set(new) - set(map(key,original)):
            raise ValueError("Unexpected or duplicated stage keys in " + stage)
        diffs = []
        for old in original:
            r = new.get(key(old), {})
            matched = r.get("seeds") == "42|43|44" and old["n_seeds"] == 3 and all(
                r.get(k+"_n") == 3 for k in ("Acc_clean","Acc_attack","Gap_to_CleanMean"))
            row = dict(stage=stage, **{k:old[k] for k in KEY}, matched=matched)
            for k in METRICS:
                a,b = old.get(k),r.get(k)
                comparable = matched and a is not None and b is not None and r[k+"_n"] == 3
                if k == "MinClassRecall" and (old["diverged"] or r.get("n_diverged")):
                    comparable = False
                row["midterm_"+k] = a
                row["rerun_"+k] = b
                row["diff_"+k] = b-a if comparable else None
            if matched:
                diffs.append(abs(row["diff_Acc_attack"]))
            rows.append(row)
        cells = [f"{fn(diffs):.2f}" if diffs else "—" for fn in (mean,median,max)]
        lines.append(f"| {stage} | {len(diffs)}/{len(original)} | " + " | ".join(cells) + " |")
    lines += ["", "表格行可跨阶段复用同一批训练，行数不代表独立重复次数。详见 [逐行差值](midterm_deltas.csv)。"]
    replay = root/"logs/legacy_replay.json"
    if replay.exists():
        result = read_json(replay)
        if (result["pairing"] and result["partition"] and result["final_test"] and
                result["final_val"] and not result["mismatch_rounds"] and result["rounds"] == 100):
            lines += ["", "## 同机代码复核", "",
                      f"原版 {result['baseline']} 与诊断版的配置 {result['replay_of']} 在同一台 GPU 上复算。"
                      "初始化、划分、参与安排和两版共有的非计时逐轮指标均一致。"
                      "该检查覆盖一个标准归一化 Krum 配置，不能据此认定所有跨机器结果一致。"]
    write_csv(output/"midterm_deltas.csv",rows)
    (output/"midterm_reproduction.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return rows


if __name__ == "__main__":
    rows = comparison(root_arg(__doc__))
    print(f"Matched {sum(r['matched'] for r in rows)}/{len(rows)} stage rows.")
