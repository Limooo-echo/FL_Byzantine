"""Single-process aggregation timings with method-independent synthetic updates.

aggregation: call aggregate() on the same tensor, with bucket order prepared.
full: additionally time client momentum, step normalization and bucket RNG.
Both include aggregate's input checks, bucket averaging and clipping iterations.
Both exclude data generation, SGD, attacks, evaluation, logging and diagnostics.
Run on an otherwise idle device.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_manifest import ALL, ROOT, _defense
import numpy as np
import torch

from src.aggregators import aggregate, step_normalize
from src.fl_trainer import (ExperimentConfig, derived_seed, make_schedule, momentum_uploads,
                            seed_everything)
from src.model import TwoLayerCNN


def permutation(seed, round_index, n):
    return np.random.default_rng(derived_seed(seed, 8, round_index)).permutation(n).tolist()


@torch.no_grad()
def benchmark(device, warmup, repeats, norm_only=False):
    if warmup < 0 or repeats < 1:
        raise ValueError("Use a nonnegative warmup count and at least one timed repetition.")
    torch.set_num_threads(1)
    seed = 42
    seed_everything(seed)
    params = json.loads((ROOT / "configs" / "final_experiments.json").read_bytes())
    config = ExperimentConfig(seed=seed, system_mode="hetero", device=device)
    steps = make_schedule(config)["local_steps"]
    active = list(range(config.num_clients))
    dim = sum(p.numel() for p in TwoLayerCNN().parameters())
    # Generate on CPU so the same seed also gives the same inputs on CUDA.
    raw = torch.randn(len(active), dim, generator=torch.Generator().manual_seed(seed)).mul_(1e-3).to(device)
    print(f"device={device}, m={len(active)}, d={dim}, seed={seed}, warmup={warmup}, repeats={repeats}",
          flush=True)
    if raw.is_cuda:
        print(torch.cuda.get_device_name(raw.device), flush=True)
    options = {name: _defense(name, params) for name in ALL}
    if norm_only:
        options = {"norm_clipping": _defense("norm_clipping", params)}
    times = {(name, scope): [] for name in options for scope in ("aggregation", "full")}
    # Keep independent previous centers per scope. Momentum is only in full.
    memory, centers = {}, {}
    order_rng = np.random.default_rng(seed)
    for index in range(1, warmup + repeats + 1):
        order = permutation(seed, index, len(active))
        # Rotate execution order to reduce systematic differences due to device clocks.
        pairs = list(times)
        order_rng.shuffle(pairs)
        for method, scope in pairs:
            opt = options[method]
            x = raw
            bucket_order = order if opt["bucket_size"] > 1 else None
            if raw.is_cuda:
                torch.cuda.synchronize(raw.device)
            start = time.perf_counter_ns()
            if scope == "full":
                x = momentum_uploads(raw, active, opt["momentum_beta"], memory)
                if opt["step_norm"]:
                    cap = opt["norm_cap"] if opt["norm_mode"] == "capped" else None
                    x = step_normalize(x, steps, config.e_ref, cap=cap)
                if opt["bucket_size"] > 1:
                    bucket_order = permutation(seed, index, len(active))
            result, _ = aggregate(
                opt["aggregator"], x, config.byzantine_bound, diagnostics=None,
                bucket_order=bucket_order, bucket_size=opt["bucket_size"],
                center=centers.get(scope) if method == "centered_clipping" else None,
                clip_iterations=opt["clip_iterations"], clip_radius_scale=opt["clip_radius_scale"])
            if raw.is_cuda:
                torch.cuda.synchronize(raw.device)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if method == "centered_clipping":
                centers[scope] = result
            if index > warmup:
                times[method, scope].append(elapsed)
            if index == warmup + repeats and not torch.isfinite(result).all():
                raise ValueError(f"Nonfinite output from {method} ({scope})")

    rows = []
    for (method, scope), samples in times.items():
        p25, median, p75 = np.percentile(samples, [25, 50, 75])
        rows.append(dict(method=method, mean_ms=np.mean(samples),
                         std_ms=np.std(samples, ddof=1) if repeats > 1 else None,
                         median_ms=median, p25_ms=p25, p75_ms=p75, scope=scope))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--warmup", default=20, type=int)
    parser.add_argument("--repeats", default=100, type=int)
    parser.add_argument("--norm-only", action="store_true", help="Time just the fixed-radius norm clipper.")
    args = parser.parse_args()
    rows = benchmark(args.device, args.warmup, args.repeats, args.norm_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(args.out)
    print(f"{len(rows)} measurements saved to {args.out}")


if __name__ == "__main__":
    main()
