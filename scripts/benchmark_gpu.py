"""Measure concurrent full-CNN FL throughput on disposable trials, not production seeds."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"


def probe(conn, device, data_dir, rounds):
    try:
        import torch
        from src.fl_trainer import ExperimentConfig, run_experiment, derived_seed
        from src.data import load_fashion_mnist
        torch.set_num_threads(1)
        data = load_fashion_mnist(data_dir, device, derived_seed(42, 1))
        base = dict(device=device, data_dir=data_dir, partition_type="dirichlet", alpha=0.1,
                    system_mode="hetero", aggregator="krum", step_norm=True, eta_l=.05)
        if "record_diagnostics" in ExperimentConfig.__dataclass_fields__:
            base.update(record_diagnostics=True)
        run_experiment(ExperimentConfig(num_rounds=1, **base), data)
        conn.send("ready")
        while conn.recv():
            start = time.perf_counter()
            result = run_experiment(ExperimentConfig(num_rounds=rounds, **base), data)
            if result["summary"]["diverged"]:
                raise ValueError("Unexpected divergence during calibration")
            peak = 0
            if device.startswith("cuda"):
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_reserved() / 2**20
            conn.send(dict(seconds=time.perf_counter() - start, peak_MiB=peak,
                           acc=result["final_test"]["acc"]))
    except Exception:
        conn.send(dict(error=traceback.format_exc()))
    finally:
        conn.close()


def receive(conn, timeout=240):
    if not conn.poll(timeout):
        raise TimeoutError("Probe timed out")
    response = conn.recv()
    if isinstance(response, dict) and "error" in response:
        raise RuntimeError(response["error"])
    return response


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8, 12, 16])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    workers, records = [], []
    try:
        for level in sorted(set(args.levels)):
            if level <= 0 or args.rounds <= 0:
                raise ValueError("Positive counts required")
            previous = len(workers)
            for _ in range(previous, level):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=probe, args=(child, args.device, args.data_dir, args.rounds))
                proc.start()
                child.close()
                workers.append((parent, proc))
            for conn, proc in workers[previous:]:
                if receive(conn) != "ready":
                    raise RuntimeError("Probe failed its warm-up")
            t0 = time.monotonic()
            for conn, proc in workers:
                conn.send(True)
            replies = [receive(conn) for conn, proc in workers]
            elapsed = time.monotonic() - t0
            accuracies = [r["acc"] for r in replies]
            if max(accuracies) != min(accuracies):
                raise RuntimeError("Concurrent seed replay mismatch")
            row = dict(workers=level, seconds=elapsed, rounds=args.rounds,
                       projected_runs_hour=36 * level * args.rounds / elapsed,
                       peak_reserved_MiB=max(r["peak_MiB"] for r in replies), acc=accuracies[0])
            records.append(row)
            best = max(r["projected_runs_hour"] for r in records)
            # Prefer fewer processes when throughput is within 3% of the maximum.
            selected = min(r["workers"] for r in records if r["projected_runs_hour"] >= best*.97)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(selected=selected, results=records), indent=2))
            tmp.replace(args.out)
            print(json.dumps(row), flush=True)
            if level >= 8 and (row["projected_runs_hour"] < best*.90 or
                               row["peak_reserved_MiB"] * level > 30000):
                break
    except Exception:
        traceback.print_exc()
        if not records:
            raise
    finally:
        for conn, proc in workers:
            if proc.is_alive():
                proc.terminate()
            proc.join(10)
            conn.close()


if __name__ == "__main__":
    main()
