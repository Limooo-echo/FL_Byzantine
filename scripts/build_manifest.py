"""Create a priority-ordered experiment manifest with exact configuration reuse.

Run from the repo with --out /path/to/manifest.json. Add --add-tuning for
the optional balanced validation grid. After those runs finish, rebuild with
--select-tuning /path/to/raw_results to append independent tuned evaluations.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.legacy.midterm import PARTITIONS, ExperimentConfig, save_json, stage_configs, tuning_key


CLEAN_SIGN = ("none", "sign_flip")
ATTACKS = CLEAN_SIGN + ("whitebox_copy_norm", "whitebox_copy_raw")
KRUM = ("krum_raw", "krum_standard", "krum_capped")
NEW = ("bucket_median", "bucket_krum", "centered_clipping", "momentum_krum")
STANDARD = ("mean", "median", "krum_standard", "bulyan") + NEW
ALL = KRUM + tuple(name for name in STANDARD if name != "krum_standard")


def load(path):
    return Path(path).read_bytes()


def config_id(config):
    """IDs exclude the stage/priority: one trial can count in multiple tables."""
    key = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def _defense(method, params):
    """Configure the eight common-preprocessing methods and two Krum variants."""
    mode = {"krum_raw": "raw", "krum_capped": "capped"}.get(method, "standard")
    agg = {"bucket_median": "median", "bucket_krum": "krum", "momentum_krum": "krum"}
    return dict(
        aggregator="krum" if method in KRUM else agg.get(method, method),
        norm_mode=mode, step_norm=mode != "raw", norm_cap=params["norm_cap"],
        bucket_size=params["bucket_size"] if method.startswith("bucket_") else 1,
        momentum_beta=params["momentum_beta"] if method == "momentum_krum" else 0.0,
        clip_iterations=params["clip_iterations"], clip_radius_scale=params["clip_radius_scale"],
        record_diagnostics=True,
    )


def _read_validation(directory, task):
    """Use the fixed validation split only. Never select on test performance."""
    result = json.loads(load(directory / (task["id"] + ".json")))
    if result["config"] != task["config"]:
        raise ValueError(f"Validation configuration mismatch for {task['id']}")
    if result["summary"]["diverged"]:
        return None
    history = result["history"]
    if len(history) != task["config"]["num_rounds"] or any(
            row["round"] != index for index, row in enumerate(history, 1)):
        raise ValueError(f"Incomplete validation result for {task['id']}")
    score = result["final_val"]["acc"]
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Bad validation accuracy for {task['id']}")
    return score


def build_manifest(device="cuda", data_dir="data", *, add_tuning=False, select_tuning=None):
    sources = {}

    def read_config(filename):
        raw = load(ROOT / filename)
        sources[filename] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    mid = read_config("configs/midterm_reproduction.json")
    params = read_config("configs/final_experiments.json")
    tuning = read_config(mid["tuning_file"])
    if tuning["num_rounds"] != mid["num_rounds"]:
        raise ValueError("Pretrained tuning budget does not match the requested budget.")
    seeds = mid["seeds"]
    if set(seeds) & set(params["validation_seeds"]):
        raise ValueError("Confirmatory seeds may not overlap exploration seeds.")
    base = ExperimentConfig(
        device=device, data_dir=str(data_dir), num_clients=mid["num_clients"],
        byzantine_bound=mid["byzantine_bound"], num_rounds=mid["num_rounds"],
        batch_size=mid["batch_size"], zeta_eval_every=mid["zeta_eval_every"], e_ref=mid["e_ref"],
    )
    common = dict(asdict(base), partition_type="dirichlet", alpha=params["alpha"],
                  system_mode="hetero", eta_l=params["eta_l"], eta_s=params["eta_s"])
    tasks = {}

    def add(priority, stage, method, config, purpose="primary", scale=1.0):
        ident = config_id(config)
        task = tasks.setdefault(ident, dict(id=ident, priority=priority, config=config,
                                             method=method, refs=[]))
        if task["config"] != config or task["method"] != method:
            raise ValueError(f"Conflicting task identity for {ident}")
        ref = dict(stage=stage, purpose=purpose, eta_s_scale=scale)
        if ref in task["refs"]:
            raise ValueError(f"Repeated table reference for {ident}: {ref}")
        task["refs"].append(ref)
        return task

    def trial(priority, stage, method, seed, attack, **overrides):
        c = {**common, **_defense(method, params), "seed": seed, "attack": attack,
             "num_malicious": 0 if attack == "none" else params["num_malicious"], **overrides}
        return add(priority, stage, method, c)

    alt = params["eta_l_alternate"]
    # P1: pair runs within seed before moving on to the next. In homogeneous
    # B/E use the original unscaled Bulyan and Krum just as in stage 1.
    for seed in seeds:
        for method, attack in product(KRUM, CLEAN_SIGN):
            trial("P1", "A", method, seed, attack)
        for method in ("krum_raw", "bulyan"):
            homogeneous = dict(system_mode="homo", norm_mode="raw", step_norm=False, eta_l=alt)
            for attack in CLEAN_SIGN:
                trial("P1", "B", method, seed, attack, **homogeneous)
            trial("P1", "E", method, seed, "none", partition_type="iid", alpha=0.5, **homogeneous)
        for method, attack in product(KRUM, CLEAN_SIGN):
            trial("P1", "C", method, seed, attack, eta_l=alt)
        for method in ("krum_standard", "krum_capped"):
            trial("P1", "D", method, seed, "whitebox_copy_norm")

    for seed, method, attack in product(seeds, STANDARD, ATTACKS):
        trial("P2", "main", method, seed, attack)

    # Exact legacy generator + saved choices, including the two non-default
    # sensitivity scales. Preserve its raw/normalized flags even when E=5.
    for stage in mid["stages"]:
        for legacy, purpose, scale in stage_configs(stage, base, seeds, mid["eta_s_scales"]):
            best = tuning["best"][tuning_key(legacy)]
            method = legacy.aggregator
            if method == "krum":
                method = "krum_standard" if legacy.step_norm else "krum_raw"
            config = {**asdict(legacy), **_defense(method, params), "step_norm": legacy.step_norm,
                      "norm_mode": "standard" if legacy.step_norm else "raw",
                      "eta_l": best["eta_l"], "eta_s": best["eta_s"] * scale}
            add("P3", stage, method, config, purpose, scale)

    for seed in seeds:
        trial("P4", "F1", "krum_capped", seed, "whitebox_copy_raw")
    for seed, method, attack in product(params["validation_seeds"], ALL, CLEAN_SIGN):
        trial("P4", "F2", method, seed, attack)
    for seed, cap, lr, attack in product(seeds, params["cap_grid"], (params["eta_l"], alt), CLEAN_SIGN):
        trial("P5", "F3", "krum_capped", seed, attack, norm_cap=cap, eta_l=lr)
    for seed, method, attack in product(seeds, STANDARD, CLEAN_SIGN):
        trial("P5", "F4", method, seed, attack, alpha=params["alpha_alternate"])
    for seed, method, attack in product(seeds, STANDARD, CLEAN_SIGN):
        if method != "bucket_krum":
            trial("P6", "F5", method, seed, attack, dropout_k=params["dropout_k"])
    for seed in seeds:
        for scale, attack in product(params["radius_scale_grid"], CLEAN_SIGN):
            trial("P6", "F6", "centered_clipping", seed, attack, clip_radius_scale=scale)
        for beta, attack in product(params["momentum_beta_grid"], CLEAN_SIGN):
            trial("P6", "F6", "momentum_krum", seed, attack, momentum_beta=beta)
    for seed, (partition, alpha) in product(seeds, PARTITIONS):
        trial("P6", "F7", "mean", seed, "sign_flip", num_malicious=params["critical_num_malicious"],
              partition_type=partition, alpha=alpha, system_mode="homo", eta_l=alt,
              norm_mode="raw", step_norm=False)

    winners = {}
    if add_tuning or select_tuning is not None:
        grid = product(tuning["eta_l_grid"], tuning["eta_s_grid"], NEW)
        for lr, sr, method in grid:
            candidates = [trial("P7", "F8_tune", method, seed, "none", eta_l=lr, eta_s=sr)
                          for seed in tuning["seeds"]]
            if select_tuning is not None:
                scores = [_read_validation(Path(select_tuning), task) for task in candidates]
                if None in scores:
                    continue
                score = sum(scores) / len(scores)
                # Ties use the first grid point, as in the original tuner.
                if method not in winners or score > winners[method]["mean_val_acc"]:
                    winners[method] = dict(eta_l=lr, eta_s=sr, mean_val_acc=score)
        if select_tuning is not None:
            if set(winners) != set(NEW):
                raise ValueError("At least one defense diverged for its entire validation grid.")
            for seed, method, attack in product(params["tuned_evaluation_seeds"], NEW, ATTACKS):
                best = winners[method]
                trial("P8", "F8_eval", method, seed, attack, eta_l=best["eta_l"], eta_s=best["eta_s"])

    counts = Counter(t["priority"] for t in tasks.values())
    stages = Counter(ref["stage"] for task in tasks.values() for ref in task["refs"])
    return dict(schema_version=2, source_sha256=sources, n_tasks=len(tasks),
                priority_counts=dict(counts), stage_counts=dict(stages),
                F8_winners=winners, tasks=list(tasks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--add-tuning", action="store_true")
    parser.add_argument("--select-tuning", type=Path, metavar="RAW_RESULTS_DIR",
                        help="Require completed F8 validation runs and add held-out evaluations.")
    args = parser.parse_args()
    manifest = build_manifest(args.device, args.data_dir, add_tuning=args.add_tuning,
                              select_tuning=args.select_tuning)
    save_json(args.out, manifest)
    print(json.dumps({key: val for key, val in manifest.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
