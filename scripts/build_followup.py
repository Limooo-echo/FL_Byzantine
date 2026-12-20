"""Construct the independent white-box and fixed-radius norm-clipping supplement.

Clone each seed's clean setup. The clipping radius is calibrated using only the
observed norms from the exploratory clean Mean run. No accuracy is consulted.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import math
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_experiments import save_json
from scripts.build_manifest import ATTACKS, STANDARD, config_id
from scripts.report_helpers import read_json, root_arg
from src.aggregators import NORM_CLIP_REFERENCE


def calibration(root, row):
    name = row["id"]
    path = root / "raw_results" / (name + ".json")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != read_json(root / "checksums.json")[name]:
        raise ValueError("Unverified reference file")
    run = read_json(path)
    if run["config"] != row["config"] or run["summary"]["diverged"]:
        raise ValueError("Bad clean calibration run")
    values = [x for h in run["history"] for x in h["diagnostics"]["input_norms"]]
    if len(values) != 3000 or not all(math.isfinite(n) and n >= 0 for n in values):
        raise ValueError("Expect 30 complete input norms for every round")
    return dict(id=name, sha256=sha, observed_median=statistics.median(values),
                n=len(values), radius=NORM_CLIP_REFERENCE,
                description="Frozen from clean standardized Mean, seed 42, all participating updates.")


def build(root):
    parent = json.loads((root / "manifest.json").read_bytes())
    ids = {t["id"] for t in parent["tasks"]}
    clean = {}
    for t in parent["tasks"]:
        cfg = t["config"]
        if (t["method"] in STANDARD and cfg["attack"] == "none" and
                any(ref["stage"] in ("F2", "main") for ref in t["refs"])):
            k = cfg["seed"], t["method"]
            if k in clean:
                raise ValueError("Ambiguous clean trial")
            clean[k] = t
    if set(clean) != {(seed, m) for seed in range(42, 55) for m in STANDARD}:
        raise ValueError("Missing clean references")
    ref = calibration(root, clean[42, "mean"])
    tasks = []

    def add(stage, seed, method, attack, scale=1.):
        template = clean[seed, "mean" if method == "norm_clipping" else method]
        cfg = dict(template["config"], attack=attack, num_malicious=0 if attack == "none" else 6)
        if method == "norm_clipping":
            cfg.update(aggregator="norm_clipping", clip_radius_scale=scale)
        if (cfg["eta_l"],cfg["eta_s"],cfg["alpha"],cfg["dropout_k"],cfg["system_mode"],
                cfg["norm_mode"],cfg["num_rounds"]) != (.05,1.,.1,0,"hetero","standard",100):
            raise ValueError("Expected the shared main conditions")
        name = config_id(cfg)
        if name in ids:
            raise ValueError(f"Duplicated run: {name}")
        ids.add(name)
        tasks.append(dict(id=name, priority={"F9":"P10","F10":"P9","F11":"P11"}[stage],
                          config=cfg, method=method,
                          refs=[dict(stage=stage,purpose="primary",eta_s_scale=1.)]))

    # Within each seed, keep all four fixed-radius conditions together.
    for seed in range(42,55):
        for attack in ATTACKS:
            add("F10", seed, "norm_clipping", attack)
    for seed in range(45,55):
        for method in STANDARD:
            for attack in ATTACKS[2:]:
                add("F9", seed, method, attack)
    for seed in range(42,45):
        for scale in (.5,2.):
            for attack in ATTACKS:
                add("F11", seed, "norm_clipping", attack, scale)
    return dict(schema_version=2, source_sha256=parent["source_sha256"], calibration=ref, tasks=tasks,
                n_tasks=len(tasks), priority_counts=dict(Counter(t["priority"] for t in tasks)),
                stage_counts=dict(Counter(t["refs"][0]["stage"] for t in tasks)))


if __name__ == "__main__":
    parent = root_arg(__doc__)
    manifest = build(parent)
    out = parent / "additional" / "manifest.json"
    if out.exists() and read_json(out) != manifest:
        raise ValueError("Existing follow-up manifest is different")
    save_json(out,manifest)
    print({k:v for k,v in manifest.items() if k!="tasks"})
