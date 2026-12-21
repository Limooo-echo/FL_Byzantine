"""Independent checks for downloaded experiment files and paired schedules."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, require_complete=False, source=None):
    def load(name):
        return json.loads((root / name).read_bytes())
    manifest, env, checks = load("manifest.json"), load("environment.json"), load("checksums.json")
    expected = {t["id"]: t for t in manifest["tasks"]}
    if len(expected) != manifest["n_tasks"] or not set(checks) <= set(expected):
        raise ValueError("Manifest and checksum IDs inconsistent")
    if source:
        for name, h in env["files"].items():
            if digest(source / name) != h:
                raise ValueError("Source differs from deployment: " + name)
    for name, h in env["data"].items():
        data_dir = root / "data"
        if root.name in {"additional", "strong_attacks"} and not data_dir.exists():
            data_dir = root.parent / "data"
        if digest(data_dir / name) != h:
            raise ValueError("Dataset checksum mismatch: " + name)
    extra = {p.stem for p in (root / "raw_results").glob("*.json")} - set(checks)
    if extra:
        raise ValueError(f"{len(extra)} local runs have no registered checksum")
    calibration = manifest.get("calibration")
    if calibration is None and root.name == "strong_attacks":
        # This deployment reused the previous frozen radius without duplicating
        # its calibration block. Every recorded radius is checked against it.
        supplement = root.parent / "additional" / "manifest.json"
        calibration = (json.loads(supplement.read_bytes())["calibration"] if supplement.is_file()
                       else {"radius": 0.3332323431968689})
    reference, counts, cohorts = {}, Counter(), Counter()
    for ident, h in checks.items():
        t = expected[ident]
        path = root / "raw_results" / (ident + ".json")
        if digest(path) != h:
            raise ValueError("Digest mismatch: " + ident)
        r = json.loads(path.read_bytes())
        c = t["config"]
        def check(ok, message):
            if not ok:
                raise ValueError(ident + " " + message)
        check(r["config"] == c and r["run_meta"]["id"] == ident, "configuration mismatch")
        check(r["run_meta"]["code_sha256"] == env["code_sha256"], "unknown code")
        p, s = r["pairing"], r["summary"]
        plan = p["schedule"]
        failed = s["diverged"]
        check(len(r["history"]) == (s["diverged_round"] if failed else c["num_rounds"]), "round count")
        check(bool(r["history"][-1]["diverged"]) == failed, "divergence flag")
        for name, key, value in [
            ("initial", c["seed"], p["initial_params_sha256"]),
            ("partition", (c["seed"], c["partition_type"], c["alpha"]), p["partition_sha256"]),
            ("participants", (c["seed"],c["dropout_k"]), plan["participants"]),
            ("malicious", (c["seed"],c["num_malicious"]), plan["malicious_ids"]),
            ("steps", (c["seed"],c["system_mode"]), plan["local_steps"]),
        ]:
            check(reference.setdefault((name,key), value) == value, "pairing mismatch: " + name)
        samples = 0
        for i, row in enumerate(r["history"]):
            d = row["diagnostics"]
            a = plan["participants"][i]
            f = len(set(plan["malicious_ids"]) & set(a))
            check(row["round"] == i+1 and d["active_ids"] == a and len(a) == 30-c["dropout_k"], "schedule")
            check(d["active_malicious_count"] == f and abs(row["active_malicious_frac"]-f/len(a)) < 1e-6, "malicious fraction")
            samples += sum(plan["local_steps"][j] for j in a)*c["batch_size"]
            check(row["cum_samples"] == samples, "sample budget")
            if row["diverged"]:
                continue
            check(len(row["per_class_recall"])==10 and len(d["raw_norms"])==len(a), "missing diagnostics")
            if c["aggregator"] == "krum":
                check(len(d["selected_ids"]) == c["bucket_size"] and set(d["selected_ids"]) <= set(a), "Krum winner")
                if "counterfactual_krum" in d:
                    check(d["counterfactual_krum"][c["norm_mode"]] == d["selected_ids"][0], "shadow selection")
            if c["aggregator"] == "norm_clipping":
                if not calibration:
                    raise ValueError("Missing clipping calibration")
                radius = calibration["radius"] * c["clip_radius_scale"]
                check(d["clip_radius"] == radius and len(d["norm_clip_factors"]) == len(a), "norm radius")
                for norm,factor in zip(d["input_norms"], d["norm_clip_factors"]):
                    check(norm is not None and abs(factor-1/max(1,norm/radius)) < 1e-5,"norm factor")
            if c["aggregator"] == "bulyan":
                keep = len(a) - 4*c["byzantine_bound"]
                check(len(d["selected_ids"])==len(a)-2*c["byzantine_bound"], "Bulyan candidates")
                check(sum(d["bulyan_coordinate_counts"]) == keep*d["coordinate_dim"], "coordinate count")
            if c["bucket_size"] == 2:
                check(sorted(j for g in d["buckets"] for j in g) == a, "bucket membership")
                check(d["contaminated_bucket_count"] <= f, "bucket count")
            if row["attack_target_client"] is not None:
                target = row["attack_target_client"]
                check(target in a and target not in plan["malicious_ids"], "copy target")
                check(d["target_steps"] == plan["local_steps"][target], "target steps")
                for actual, factor in zip(d["observed_copy_factors"], d["copy_factors"]):
                    if actual is not None:
                        check(abs(actual - factor) < 1e-4 * max(1,factor), "copy multiplier")
        counts["diverged" if failed else "complete"] += 1
        cohorts[t["priority"]] += 1
    summary = dict(tasks=len(expected), verified=len(checks), missing=len(expected)-len(checks),
                   states=dict(counts), priorities=dict(sorted(cohorts.items())))
    if require_complete and summary["missing"]:
        raise ValueError(f"Missing runs: {summary['missing']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", type=Path, help="Optional byte-for-byte deployment source directory")
    parser.add_argument("--require-complete", action="store_true")
    a = parser.parse_args()
    print(json.dumps(verify(a.root, a.require_complete, a.source), indent=2))
