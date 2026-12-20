"""Archive I/O shared by the summary, diagnostic and plotting commands."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


METHODS = {
    "mean": "Mean", "median": "Median", "krum_raw": "Krum · raw",
    "krum_standard": "Krum · standard", "bulyan": "Bulyan", "krum_capped": "Krum · cap",
    "bucket_median": "Bucket-Median", "bucket_krum": "Bucket-Krum",
    "centered_clipping": "Centered clipping", "momentum_krum": "Momentum-Krum",
    "norm_clipping": "Norm clipping",
}
SCENARIO = ("partition_type", "alpha", "system_mode", "dropout_k", "num_clients",
            "byzantine_bound", "num_rounds", "batch_size", "e_ref", "zeta_eval_every")
METHOD = ("method", "aggregator", "step_norm", "norm_mode", "norm_cap", "bucket_size",
          "momentum_beta", "clip_iterations", "clip_radius_scale", "eta_l", "eta_s")
ATTACK = ("attack", "num_malicious")
DESIGN = ("cohort",) + SCENARIO + METHOD + ATTACK


def root_arg(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, required=True, help="Archive with manifest.json and raw_results/")
    return parser.parse_args().root


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def archive_tasks(root):
    """Join the two manifests in memory. Keep each immutable raw result in its own archive."""
    seen = set()
    for source in ("base", "additional"):
        path = (root if source == "base" else root / "additional") / "manifest.json"
        if source == "additional" and not path.is_file():
            continue
        for task in read_json(path)["tasks"]:
            if task["id"] in seen:
                raise ValueError("Duplicate manifest id: " + task["id"])
            seen.add(task["id"])
            yield dict(task, archive=source)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    """Replace, never append. A running queue can be summarized repeatedly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        if keys:
            output = csv.DictWriter(stream, fieldnames=keys)
            output.writeheader()
            output.writerows(rows)
    tmp.replace(path)


def metadata(task):
    c = task["config"]
    row = {key: c.get(key) for key in SCENARIO + METHOD + ATTACK}
    row.update(method=task["method"], norm_mode=c.get("norm_mode") or
               ("standard" if c.get("step_norm") else "raw"))
    seed = c["seed"]
    if seed in range(42, 45):
        cohort = "exploratory"
    elif seed in range(45, 55):
        cohort = "validation"
    else:
        cohort = "tuned_evaluation" if seed in range(55, 58) else "other"
    return dict(id=task["id"], archive=task.get("archive", "base"),
                stages="|".join(sorted({ref["stage"] for ref in task["refs"]})),
                cohort=cohort, seed=seed, **row)


def load_run(root, task):
    """Ignore incomplete temporary files. Reject ambiguous results rather than silently pooling them."""
    source = root / "additional" if task.get("archive") == "additional" else root
    path = source / "raw_results" / (task["id"] + ".json")
    if not path.is_file():
        return None
    r = read_json(path)
    if r.get("run_meta", {}).get("id", task["id"]) != task["id"]:
        raise ValueError(f"{path.name} has a different run id than the manifest")
    old = r["config"]
    actual = dict(norm_cap=2.5, bucket_size=1, momentum_beta=0.0, clip_iterations=3, clip_radius_scale=1.0)
    actual.update(old)
    actual["norm_mode"] = old.get("norm_mode") or ("standard" if old.get("step_norm") else "raw")
    for k, v in task["config"].items():
        if k not in ("device", "data_dir", "record_diagnostics") and actual.get(k) != v:
            raise ValueError(f"{path.name} has a different {k} than the manifest")
    n = len(r["history"])
    expected = task["config"]["num_rounds"]
    if not 0 < n <= expected or (n != expected and not r["summary"]["diverged"]):
        raise ValueError(f"{path.name} has incomplete history")
    if any(h["round"] != i for i, h in enumerate(r["history"], 1)):
        raise ValueError(f"{path.name} has non-sequential rounds")
    if bool(r["history"][-1]["diverged"]) != bool(r["summary"]["diverged"]):
        raise ValueError(f"{path.name} has conflicting divergence states")
    if not 0. <= r["final_test"]["acc"] <= 1.:
        raise ValueError(f"{path.name} has invalid final test accuracy")
    return r


def pairing_id(run):
    """Match initial weights, partition, participants, steps and minibatch stream; f may differ."""
    p = run["pairing"]
    key = [p["initial_params_sha256"], p["partition_sha256"], p.get("minibatch_seed_stream"),
           p["schedule"]["participants"], p["schedule"]["local_steps"]]
    return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def group_by(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    for key, members in groups.items():
        yield dict(zip(fields, key)), members


def avg(seq):
    values = [v for v in seq if v is not None and math.isfinite(v)]
    return mean(values) if values else None


def stats(rows, fields):
    out = {}
    for key in fields:
        vals = [r[key] for r in rows if r[key] is not None and math.isfinite(r[key])]
        out[key] = mean(vals) if vals else None
        out[key + "_std"] = stdev(vals) if len(vals) > 1 else None
        out[key + "_n"] = len(vals)
    return out
