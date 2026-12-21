"""Incremental verified download over OpenSSH. No credentials or data sent to other services."""
import argparse
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
INFO = ("status.json", "manifest.json", "checksums.json", "environment.json",
        "benchmark_gpu.json", "summaries/benchmark_aggregation.csv", "logs/events.jsonl",
        "logs/training.log", "logs/strong_run.log", "logs/bench.log", "logs/data_md5.txt", "logs/gpu.csv",
        "logs/legacy_replay.json",
        "configs/tuning.json", "configs/midterm_reproduction.json", "configs/final_experiments.json")
FINAL = {"finished", "deadline", "partial", "interrupted", "needs_review"}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def ssh(args, command):
    cmd = ["ssh", "-p", str(args.port), "-i", str(args.key), "-o", "BatchMode=yes",
           "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
           "-o", "UserKnownHostsFile=" + str(args.known_hosts), "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
           args.host, "cd " + shlex.quote(args.remote) + " && " + command]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=240)
    if res.returncode:
        raise RuntimeError(res.stderr.decode(errors="replace")[-800:])
    return res.stdout


def pull(args, names, hashes=None):
    # Capture mutable log and status files in memory before adding them to the tar stream.
    remote = ("import io,sys,tarfile,pathlib; t=tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz');\n"
              "for n in sys.argv[1:]:\n"
              " p=pathlib.Path(n)\n"
              " if not p.is_file(): continue\n"
              " data=p.read_bytes(); i=tarfile.TarInfo(n); i.size=len(data); t.addfile(i,io.BytesIO(data))\n"
              "t.close()")
    buf = ssh(args, shlex.join([args.python, "-c", remote, *names]))
    expected = set(names)
    with tarfile.open(fileobj=io.BytesIO(buf), mode="r:gz") as tar:
        for item in tar:
            if not item.isfile() or item.name not in expected:
                raise ValueError("Unexpected archive member")
            expected.remove(item.name)
            data = tar.extractfile(item).read()
            if hashes and hashlib.sha256(data).hexdigest() != hashes[Path(item.name).stem]:
                raise ValueError("Corrupt transfer: " + item.name)
            save(args.root / item.name, data)
    if hashes and expected:
        raise ValueError(f"Missing remote results: {sorted(expected)}")


def sync(args):
    pull(args, INFO)
    status = json.loads((args.root / "status.json").read_bytes())
    hashes = json.loads((args.root / "checksums.json").read_bytes())
    tasks = json.loads((args.root / "manifest.json").read_bytes())["tasks"]
    known = {row["id"] for row in tasks}
    missing = []
    for ident, digest in hashes.items():
        if ident not in known or not re.fullmatch("[a-f0-9]{24}", ident):
            raise ValueError("Invalid experiment ID")
        name = "raw_results/" + ident + ".json"
        path = args.root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            missing.append(name)
    for i in range(0, len(missing), 48):
        pull(args, missing[i:i+48], hashes)
    if status["state"] == "finished" and (set(hashes) != known or len(hashes) != status["total"]):
        raise ValueError("Final manifest/checksum mismatch, retrying after transition.")
    counts = {}
    for t in tasks:
        if t["id"] in hashes:
            counts[t["priority"]] = counts.get(t["priority"], 0) + 1
    info = dict(at=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                state=status["state"], verified=len(hashes), downloaded=len(missing),
                by_priority=counts, total=len(tasks), failures=status["failures"])
    save(args.root / "backup.json", json.dumps(info, indent=2).encode())
    print(json.dumps(info), flush=True)
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--known-hosts", type=Path, required=True)
    p.add_argument("--remote", required=True, help="Remote batch directory containing manifest.json")
    p.add_argument("--python", default="python3", help="Python executable on the remote host")
    p.add_argument("--watch-until", type=dt.datetime.fromisoformat,
                   help="ISO deadline including timezone. Without it, synchronize just once.")
    p.add_argument("--interval", type=int, default=900)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--analysis-root", type=Path, help="Parent archive for combined summaries.")
    p.add_argument("--wait-for-main", action="store_true",
                   help="Start supplemental polling after the main backup is complete.")
    args = p.parse_args()
    if args.watch_until and args.watch_until.tzinfo is None:
        p.error("Timezone offset required")
    if args.wait_for_main:
        if not args.watch_until or not args.analysis_root or args.analysis_root.resolve() == args.root.resolve():
            p.error("--wait-for-main requires --watch-until and a separate --analysis-root")
        print("Waiting for the main backup.", flush=True)
        marker = args.analysis_root / "backup.json"
        while time.time() < args.watch_until.timestamp():
            if marker.exists():
                main_backup = json.loads(marker.read_bytes())
                if main_backup["state"] == "finished" and main_backup["verified"] == main_backup["total"]:
                    # Leave time for final analysis by the main watcher and GPU calibration.
                    time.sleep(max(0, 90 - (time.time() - marker.stat().st_mtime)))
                    break
                if main_backup["state"] in FINAL:
                    raise RuntimeError("Incomplete primary archive. Inspect its status before continuing.")
            time.sleep(30)
        else:
            raise TimeoutError("Primary backup did not finish within the allocation.")
    next_sync, last_phase = 0, None
    while True:
        try:
            # Check for priority boundaries more often than the 15-minute transfer interval.
            status = json.loads(ssh(args, "cat status.json"))
            phase = sorted(set(row["priority"] for row in status["active"]))
            final = status["state"] in FINAL
            stale = time.time() - dt.datetime.fromisoformat(status["updated"]).timestamp() > 300
            if stale and not final:
                print("No recent supervisor heartbeat. Check the server process.", flush=True)
            last_poll = args.watch_until and time.time() + 60 >= args.watch_until.timestamp()
            if final or last_poll or phase != last_phase or time.time() >= next_sync:
                started = time.time()
                status = sync(args)
                last_phase = phase
                next_sync = started + args.interval
                if args.analyze and final:
                    source = (args.analysis_root or args.root).resolve()
                    if all((source / sub / "status.json").is_file() and
                           json.loads((source / sub / "status.json").read_bytes())["state"] == "finished"
                           for sub in ("", "additional", "strong_attacks")):
                        subprocess.run([sys.executable, "-B", "-m", "reporting", "--root", str(source)],
                                       cwd=ROOT, check=True, timeout=600)
                    else:
                        print("Report deferred until all three archives are complete.", flush=True)
            if final or last_poll or not args.watch_until:
                return
        except Exception as exc:
            print(dt.datetime.now().isoformat(), str(exc)[:900], flush=True)
            if not args.watch_until:
                raise
            next_sync = 0
        if time.time() >= args.watch_until.timestamp():
            return
        time.sleep(min(60, max(1, next_sync-time.time()) if next_sync else 60))


if __name__ == "__main__":
    main()
