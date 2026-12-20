"""Wait for the main supervisor to finish, then use its GPU for the supplemental queue."""
from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    p.add_argument("--reserve-minutes", type=int, default=45)
    a = p.parse_args()
    if a.deadline.tzinfo is None or a.reserve_minutes < 0:
        p.error("Use a timezone-aware deadline and nonnegative reserve")
    root = a.root.resolve()
    out = root / "additional"
    script = Path(__file__).resolve().parent

    def run(name, *args):
        subprocess.run([sys.executable, "-u", str(script / name), *map(str, args)], check=True)

    run("build_followup.py", "--root", root)
    print("Supplement ready. Waiting for the primary archive.", flush=True)
    while time.time() < a.deadline.timestamp() - 60*a.reserve_minutes - 90:
        state = json.loads((root/"status.json").read_bytes())
        if state["state"] == "finished":
            if state["failures"] or state["waiting"] or state["active"]:
                raise ValueError("Inconsistent main completion record")
            break
        if state["state"] != "running":
            raise RuntimeError("Check main queue: " + state["state"])
        if time.time() - datetime.fromisoformat(state["updated"]).timestamp() > 600:
            raise RuntimeError("No recent main heartbeat")
        time.sleep(15)
    else:
        raise TimeoutError("Insufficient time for new trials")

    first = json.loads((out/"manifest.json").read_bytes())["tasks"][0]
    data = Path(first["config"]["data_dir"]).resolve()
    expected = json.loads((root/"environment.json").read_bytes())["data"]
    if len(expected) != 4 or any(hashlib.sha256((data/name).read_bytes()).hexdigest() != sha
                                 for name, sha in expected.items()):
        raise ValueError("Run the supplement with the same Fashion-MNIST files as the main queue")

    shutil.copyfile(root/"benchmark_gpu.json",out/"benchmark_gpu.json")
    timing = out/"summaries/benchmark_aggregation.csv"
    if not timing.exists():
        run("benchmark_aggregation.py","--norm-only","--out",timing)
    run("run_queue.py","--root",out,"--deadline",a.deadline.isoformat(),"--reserve-minutes",a.reserve_minutes)


if __name__ == "__main__":
    main()
