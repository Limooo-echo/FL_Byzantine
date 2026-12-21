"""Linux single GPU job supervisor. Each child owns one data cache and one CUDA context."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_info():
    files = [*ROOT.glob("src/*.py"), ROOT / "run_experiments.py", ROOT / "scripts/legacy/midterm.py",
             ROOT / "scripts/build_manifest.py", Path(__file__).resolve()]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), hashes


def validate(result, task, revision):
    if result["config"] != task["config"] or result["run_meta"]["code_sha256"] != revision:
        raise ValueError("Incompatible source/config in " + task["id"])
    history = result["history"]
    failed = result["summary"]["diverged"]
    last = result["summary"]["diverged_round"] if failed else result["config"]["num_rounds"]
    if len(history) != last or history[-1]["round"] != last or bool(history[-1]["diverged"]) != failed:
        raise ValueError("Partial or inconsistent history in " + task["id"])
    return "diverged" if failed else "complete"


def worker(pipe, archive, revision):
    try:
        from src.fl_trainer import ExperimentConfig, run_experiment, derived_seed
        from src.data import load_fashion_mnist
        import torch
        torch.set_num_threads(1)
        cache_key = data = None
        while True:
            task = pipe.recv()
            if task is None:
                return
            start, tick = now(), time.monotonic()
            c = ExperimentConfig(**task["config"])
            key = (c.data_dir, c.device, c.seed)
            if key != cache_key:
                data = None
                data = load_fashion_mnist(c.data_dir, c.device, derived_seed(c.seed, 1))
                cache_key = key
            result = run_experiment(c, data)
            result["run_meta"] = dict(id=task["id"], code_sha256=revision,
                                      start=start, end=now(), elapsed_seconds=time.monotonic()-tick,
                                      method=task["method"], priority=task["priority"],
                                      environment="environment.json")
            state = validate(result, task, revision)
            path = archive / "raw_results" / (task["id"] + ".json")
            write(path, result)
            pipe.send((state, hashlib.sha256(path.read_bytes()).hexdigest()))
    except EOFError:
        return
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def launch(ctx, archive, revision):
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(child, archive, revision), daemon=True)
    proc.start()
    child.close()
    return proc, parent


def stop(pair):
    proc, pipe = pair
    pipe.close()
    if proc.is_alive():
        proc.terminate()
    proc.join(4)
    if proc.is_alive():
        proc.kill()
        proc.join()


def supervise(args):
    from scripts.build_manifest import build_manifest, config_id
    import numpy as np
    import scipy
    import torch
    root = args.root.resolve()
    manifest = read(root / "manifest.json")
    revision, hashes = source_info()
    tasks = manifest["tasks"]
    if not tasks or any(config_id(t["config"]) != t["id"] for t in tasks):
        raise ValueError("Bad manifest IDs")
    if len(set(t["id"] for t in tasks)) != len(tasks):
        raise ValueError("Duplicate manifest IDs")
    config = tasks[0]["config"]
    raw = root / "raw_results"
    raw.mkdir(parents=True, exist_ok=True)
    env = dict(code_sha256=revision, files=hashes, python=sys.version, os=platform.platform(),
               numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(),
               gpu=torch.cuda.get_device_name(0) if config["device"].startswith("cuda") else "cpu",
               data={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in Path(config["data_dir"]).glob("*.gz")})
    if (root / "environment.json").exists() and read(root / "environment.json") != env:
        raise RuntimeError("Run environment changed. Start a separate archive.")
    write(root / "environment.json", env)
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        raise ValueError("Use an explicit timezone offset")
    end = deadline.timestamp() - 60*args.reserve_minutes
    jobs = args.jobs or int(read(root / "benchmark_gpu.json")["selected"])
    if jobs < 1 or args.reserve_minutes < 0:
        raise ValueError("Invalid concurrency or reserve")
    ctx = mp.get_context("spawn")
    waiting, durations, active, pool = deque(), deque(maxlen=50), {}, {}
    statuses, attempts, checksums = {}, Counter(), {}
    for t in tasks:
        ident = t["id"]
        path = raw / (ident + ".json")
        if path.is_file():
            statuses[ident] = validate(read(path), t, revision)
            checksums[ident] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            waiting.append(t)
    write(root / "checksums.json", checksums)
    started = time.time()
    initial = len(checksums)
    def log(kind, **kwargs):
        event = json.dumps(dict(time=now(), event=kind, **kwargs))
        print(event, flush=True)
        with (root / "logs/events.jsonl").open("a", encoding="utf-8") as file:
            print(event, file=file)
    def status(state):
        rate = 3600 * (len(checksums)-initial)/max(time.time()-started,1)
        write(root / "status.json", dict(state=state, updated=now(), jobs=jobs, deadline=args.deadline,
              counts=dict(Counter(statuses.values())), total=len(tasks), waiting=len(waiting),
              active=[dict(id=t["id"], method=t["method"], priority=t["priority"],
                           elapsed_s=int(time.monotonic()-tick)) for t, tick in active.values()],
              rates_per_hour=round(rate, 2), eta_hours=round((len(waiting)+len(active))/rate,2) if rate else None,
              failures=[i for i,s in statuses.items() if s in {"error","timeout"}]))
    def finish_task(slot, state, detail):
        nonlocal jobs
        t, tick = active.pop(slot)
        ident = t["id"]
        duration = time.monotonic()-tick
        if state in {"complete","diverged"}:
            checksums[ident] = detail
            write(root / "checksums.json", checksums)
            statuses[ident] = state
            if state == "complete":
                durations.append(duration)
        else:
            stop(pool.pop(slot))
            if "out of memory" in detail.lower() and jobs > 1:
                jobs -= 1
            if attempts[ident] <= args.retries and time.time() < end:
                waiting.appendleft(t)
                statuses.pop(ident, None)
            else:
                statuses[ident] = state
        log(state, id=ident, method=t["method"], priority=t["priority"], duration=round(duration,2),
            attempt=attempts[ident], detail=detail if state in {"error","timeout"} else None)
    log("start", jobs=jobs, done=initial, until=end, revision=revision)
    phase = None
    final = "interrupted"
    try:
        while True:
            for slot, (task, tick) in list(active.items()):
                proc, pipe = pool[slot]
                if pipe.poll():
                    try:
                        answer = pipe.recv()
                    except (EOFError,OSError):
                        answer = ("error", "Worker pipe closed unexpectedly")
                    finish_task(slot, *answer)
                elif not proc.is_alive():
                    finish_task(slot, "error", "Worker exited: " + str(proc.exitcode))
                elif time.monotonic()-tick > args.timeout or time.time() >= end:
                    finish_task(slot, "timeout", "Time limit reached")
            if time.time() >= end:
                final = "deadline"
                break
            if Counter(statuses.values())["error"] >= 5:
                final = "needs_review"
                break
            if not waiting and not active:
                if "P7" in manifest["priority_counts"] and "P8" not in manifest["priority_counts"] and not any(
                        s in {"error","timeout"} for s in statuses.values()):
                    expanded = build_manifest(config["device"], config["data_dir"], select_tuning=raw)
                    if expanded["tasks"][:len(tasks)] != tasks:
                        raise ValueError("Manifest changed during selection")
                    waiting.extend(expanded["tasks"][len(tasks):])
                    manifest, tasks = expanded, expanded["tasks"]
                    write(root / "manifest.json", manifest)
                    log("tuned", winners=manifest["F8_winners"])
                else:
                    final = "finished" if len(checksums)==len(tasks) else "partial"
                    break
            grace = max(15, 1.35*statistics.median(durations)) if durations else 60
            if time.time() + grace >= end and not active:
                final = "deadline"
                break
            while waiting and len(active) < jobs and time.time()+grace < end:
                slot = next(i for i in range(len(pool)+1) if i not in active)
                if slot not in pool:
                    pool[slot] = launch(ctx, root, revision)
                task = waiting.popleft()
                ident = task["id"]
                attempts[ident] += 1
                if task["priority"] != phase:
                    phase = task["priority"]
                    log("phase", priority=phase)
                active[slot] = (task, time.monotonic())
                try:
                    pool[slot][1].send(task)
                except OSError:
                    finish_task(slot, "error", "Dispatch failed")
                log("launch", id=ident, priority=phase, method=task["method"], slot=slot)
            status("running")
            time.sleep(1)
    finally:
        for pair in pool.values():
            stop(pair)
        for task, _ in active.values():
            waiting.appendleft(task)
        active.clear()
        status(final)
        log(final, states=dict(Counter(statuses.values())), remaining=len(waiting))
    return 1 if final in {"needs_review", "partial"} else 0


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--jobs", type=int, help="Default: read benchmark_gpu.json")
    p.add_argument("--deadline", required=True, help="ISO timestamp with timezone")
    p.add_argument("--reserve-minutes", type=int, default=45)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--retries", type=int, default=1)
    args = p.parse_args()
    (args.root / "logs").mkdir(parents=True, exist_ok=True)
    with (args.root / "logs/queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
