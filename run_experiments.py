"""Validation tuning, paired experiment stages, and crash-safe result tables."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

# Required by deterministic CUDA matrix multiplication; set before torch import.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from src.data import load_fashion_mnist
from src.fl_trainer import ExperimentConfig, derived_seed, run_experiment

AGGREGATORS = ("mean", "median", "krum", "bulyan")
PARTITIONS = (("iid", 0.5), ("dirichlet", 0.5), ("dirichlet", 0.1))


def save_json(path, value):
    """Atomic replacement: interrupted writes never masquerade as finished runs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def tuning_key(config):
    # Normalizing E=E_ref=5 is an identity in homo mode.
    normalized = config.step_norm if config.system_mode == "hetero" else False
    alpha = config.alpha if config.partition_type == "dirichlet" else None
    return json.dumps([config.partition_type, alpha, config.system_mode, normalized, config.aggregator])


def run_cached(config, directory, resume, data_cache):
    """Hash the complete configuration to prevent accidental stale reuse."""
    serialized = json.dumps(asdict(config), sort_keys=True)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:20]
    path = Path(directory) / f"{config.aggregator}_{config.attack}_s{config.seed}_{digest}.json"
    if resume and path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["config"] != asdict(config):
            raise ValueError(f"Cached configuration mismatch: {path}")
        return result
    print(f"Running {path.name}", flush=True)
    cache_key = (config.data_dir, config.device, config.seed)
    if cache_key not in data_cache:
        # Retain one dataset at a time to limit GPU memory use.
        data_cache.clear()
        data_cache[cache_key] = load_fashion_mnist(config.data_dir, config.device, derived_seed(config.seed, 1))
    result = run_experiment(config, data_cache[cache_key])
    save_json(path, result)
    return result


def tuning_contexts(base):
    for partition, alpha in PARTITIONS:
        for aggregator in AGGREGATORS:
            yield replace(base, partition_type=partition, alpha=alpha, aggregator=aggregator)
    for normalized, aggregator in itertools.product((False, True), AGGREGATORS):
        yield replace(base, partition_type="dirichlet", alpha=0.1, system_mode="hetero",
                      step_norm=normalized, aggregator=aggregator)


def tune(args, base):
    """Choose rates only by mean final validation accuracy across paired seeds."""
    contexts = list(tuning_contexts(base))
    tasks = []
    for context in contexts:
        for eta_l, eta_s in itertools.product(args.eta_l_grid, args.eta_s_grid):
            for seed in args.seeds:
                tasks.append((context, eta_l, eta_s, seed))
    cache = {}
    if not args.summarize_only:
        for idx, (context, eta_l, eta_s, seed) in enumerate(tasks):
            if idx % args.num_shards != args.shard_id:
                continue
            config = replace(context, eta_l=eta_l, eta_s=eta_s, seed=seed)
            run_cached(config, Path(args.results_dir) / "tune", args.resume, cache)
        if args.num_shards > 1:
            return
    best, trials = {}, []
    for context in contexts:
        candidates = []
        for eta_l, eta_s in itertools.product(args.eta_l_grid, args.eta_s_grid):
            scores = []
            for seed in args.seeds:
                config = replace(context, eta_l=eta_l, eta_s=eta_s, seed=seed)
                result = run_cached(config, Path(args.results_dir) / "tune", True, cache)
                scores.append(result["final_val"]["acc"])
            trial = dict(key=tuning_key(context), eta_l=eta_l, eta_s=eta_s,
                         mean_val_acc=float(np.mean(scores)), val_acc_by_seed=scores)
            trials.append(trial)
            candidates.append(trial)
        winner = max(candidates, key=lambda item: item["mean_val_acc"])
        best[tuning_key(context)] = winner
    save_json(Path(args.results_dir) / "tuning.json",
              dict(selection="mean final validation accuracy; no test-based selection",
                   num_rounds=base.num_rounds, seeds=args.seeds,
                   eta_l_grid=args.eta_l_grid, eta_s_grid=args.eta_s_grid, best=best, trials=trials))


def stage_configs(stage, base, seeds, sensitivity_scales):
    """Yield (configuration, purpose, eta_s multiplier), including clean pairs."""
    for seed, aggregator in itertools.product(seeds, AGGREGATORS):
        common = replace(base, seed=seed, aggregator=aggregator)
        if stage == "stage1":
            for (partition, alpha), f in itertools.product(PARTITIONS, (0, 3, 6)):
                yield replace(common, partition_type=partition, alpha=alpha, num_malicious=f,
                              attack="none" if f == 0 else "sign_flip"), "primary", 1.0
        elif stage == "stage2":
            for mode, norm, f in itertools.product(("homo", "hetero"), (False, True), (0, 6)):
                config = replace(common, partition_type="dirichlet", alpha=0.1, system_mode=mode,
                                 step_norm=norm, num_malicious=f, attack="none" if f == 0 else "sign_flip")
                yield config, "primary", 1.0
                if norm and mode == "hetero":
                    for scale in sensitivity_scales:
                        yield config, "eta_s_sensitivity", scale
        elif stage == "stage3_preview":
            for norm in (False, True):
                context = replace(common, partition_type="dirichlet", alpha=0.1,
                                  system_mode="hetero", step_norm=norm)
                for f in (0, 6):
                    yield replace(context, dropout_k=3, num_malicious=f,
                                  attack="none" if f == 0 else "sign_flip"), "dropout", 1.0
                for attack in ("none", "whitebox_copy_norm", "whitebox_copy_raw"):
                    yield replace(context, num_malicious=0 if attack == "none" else 6,
                                  attack=attack), "whitebox", 1.0


def summarize(records):
    """Pair by seed before averaging; accuracy differences are percentage points."""
    def scenario(record):
        c = record["result"]["config"]
        return (c["partition_type"], c["alpha"], c["system_mode"], c["step_norm"], c["dropout_k"],
                record["purpose"], record["eta_s_scale"])

    clean = {}
    for record in records:
        config = record["result"]["config"]
        if config["attack"] == "none" and config["num_malicious"] == 0:
            clean[(scenario(record), config["aggregator"], config["seed"])] = record["result"]["final_test"]["acc"]
    groups = {}
    for record in records:
        result, context = record["result"], scenario(record)
        config = result["config"]
        clean_acc = clean[(context, config["aggregator"], config["seed"])]
        mean_acc = clean[(context, "mean", config["seed"])]
        accuracy = result["final_test"]["acc"]
        values = dict(Acc_clean=100 * clean_acc, Acc_attack=100 * accuracy,
                      Delta_atk=100 * (clean_acc - accuracy), Gap_to_CleanMean=100 * (mean_acc - accuracy),
                      MinClassRecall=100 * result["final_test"]["min_class_recall"],
                      mean_e_t=result["summary"]["mean_e_t"], mean_zeta2=result["summary"]["mean_zeta2"],
                      agg_time_ms=result["summary"]["mean_agg_time_ms"],
                      diverged=1.0 if result["summary"].get("diverged") else 0.0)
        key = context + (config["aggregator"], config["attack"], config["num_malicious"])
        groups.setdefault(key, []).append(values)
    columns = ("partition_type", "alpha", "system_mode", "step_norm", "dropout_k", "purpose",
               "eta_s_scale", "aggregator", "attack", "num_malicious")
    rows = []
    for key, entries in groups.items():
        row = dict(zip(columns, key))
        row["n_seeds"] = len(entries)
        for metric in entries[0]:
            values = [entry[metric] for entry in entries if entry[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
            row[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return rows


def run_stage(args, base):
    path = Path(args.results_dir) / "tuning.json"
    if not path.exists() and not args.allow_untuned:
        raise ValueError("Run --stage tune first, or explicitly use --allow-untuned for development.")
    tuned = json.loads(path.read_text(encoding="utf-8"))["best"] if path.exists() else {}
    all_items = list(stage_configs(args.stage, base, args.seeds, args.eta_s_scales))
    records, cache = [], {}
    for idx, (config, purpose, scale) in enumerate(all_items):
        if not args.summarize_only and idx % args.num_shards != args.shard_id:
            continue
        key = tuning_key(config)
        if tuned and key not in tuned:
            raise ValueError(f"Missing tuning context: {key}. Re-run tuning.")
        if key in tuned:
            config = replace(config, eta_l=tuned[key]["eta_l"], eta_s=tuned[key]["eta_s"])
        config = replace(config, eta_s=config.eta_s * scale)
        use_resume = True if args.summarize_only else args.resume
        result = run_cached(config, Path(args.results_dir) / args.stage / purpose, use_resume, cache)
        records.append(dict(result=result, purpose=purpose, eta_s_scale=scale))
    if not args.summarize_only and args.num_shards > 1:
        return
    rows = summarize(records)
    directory = Path(args.results_dir) / args.stage
    save_json(directory / "summary.json", rows)
    temporary = directory / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(directory / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "stage1", "stage2", "stage3_preview"), required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--num-rounds", type=int, default=100)
    parser.add_argument("--zeta-eval-every", type=int, default=10)
    parser.add_argument("--eta-l-grid", type=float, nargs="+", default=[0.01, 0.05])
    parser.add_argument("--eta-s-grid", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--eta-s-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-untuned", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error("Seeds must be unique nonnegative integers.")
    if not (0 <= args.shard_id < args.num_shards):
        parser.error("Require 0 <= shard-id < num-shards.")
    base = ExperimentConfig(data_dir=args.data_dir, device=args.device, num_rounds=args.num_rounds,
                            zeta_eval_every=args.zeta_eval_every)
    if args.stage == "tune":
        tune(args, base)
    else:
        run_stage(args, base)


if __name__ == "__main__":
    main()
