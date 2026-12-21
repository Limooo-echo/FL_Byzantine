"""Build an isolated manifest for ALIE and Min-Max strong attacks (260 runs)."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from run_experiments import ExperimentConfig, save_json
from scripts.build_manifest import config_id
from scripts.run_queue import source_info


METHODS = (
    "mean",
    "median",
    "krum_standard",
    "krum_capped",
    "bulyan",
    "bucket_median",
    "bucket_krum",
    "centered_clipping",
    "momentum_krum",
    "norm_clipping",
)
STRONG_ATTACKS = ("alie", "min_max")
EXPLORATORY_SEEDS = (42, 43, 44)
VALIDATION_SEEDS = tuple(range(45, 55))


def method_kwargs(method):
    mode = "capped" if method == "krum_capped" else "standard"
    agg_map = {
        "krum_standard": "krum",
        "krum_capped": "krum",
        "bucket_median": "median",
        "bucket_krum": "krum",
        "momentum_krum": "krum",
    }
    return dict(
        aggregator=agg_map.get(method, method),
        norm_mode=mode,
        step_norm=True,
        norm_cap=2.5,
        bucket_size=2 if method.startswith("bucket_") else 1,
        momentum_beta=0.9 if method == "momentum_krum" else 0.0,
        clip_iterations=3,
        clip_radius_scale=1.0,
        record_diagnostics=True,
    )


def build(device="cuda", data_dir="data"):
    base = ExperimentConfig(
        device=device, data_dir=data_dir,
        partition_type="dirichlet", alpha=0.1,
        system_mode="hetero", dropout_k=0,
        num_clients=30, num_malicious=6, byzantine_bound=6,
        num_rounds=100, batch_size=64, eta_l=0.05, eta_s=1.0,
        e_ref=5.0, zeta_eval_every=10,
    )
    common = asdict(base)
    tasks = []
    seen = set()
    for priority, stage, seeds in (
        ("P1", "strong_exploratory", EXPLORATORY_SEEDS),
        ("P2", "strong_validation", VALIDATION_SEEDS),
    ):
        for seed in seeds:
            for attack in STRONG_ATTACKS:
                for method in METHODS:
                    cfg = {**common, **method_kwargs(method), "seed": seed, "attack": attack}
                    # Validate config upfront
                    ExperimentConfig(**cfg)
                    ident = config_id(cfg)
                    if ident in seen:
                        raise ValueError(f"Duplicate config {ident}")
                    seen.add(ident)
                    tasks.append(dict(
                        id=ident, priority=priority, config=cfg, method=method,
                        refs=[dict(stage=stage, purpose="primary", eta_s_scale=1.0)],
                    ))
    revision, _ = source_info()
    return dict(
        schema_version=2,
        source_sha256=revision,
        tasks=tasks,
        n_tasks=len(tasks),
        priority_counts=dict(Counter(t["priority"] for t in tasks)),
        stage_counts=dict(Counter(t["refs"][0]["stage"] for t in tasks)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-dir", default="data")
    a = p.parse_args()
    manifest = build(device=a.device, data_dir=a.data_dir)
    a.root.mkdir(parents=True, exist_ok=True)
    save_json(a.root / "manifest.json", manifest)
    print({k: v for k, v in manifest.items() if k != "tasks"})


if __name__ == "__main__":
    main()
