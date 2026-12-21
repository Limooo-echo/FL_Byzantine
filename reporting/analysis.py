"""Reduce verified raw trials to seed-level measurements, then do paired comparisons."""
from collections import Counter, defaultdict
from itertools import product
from statistics import mean, stdev
import json

from scipy.stats import t

from scripts.report_helpers import pairing_id, read_json
from scripts.verify_archive import digest, verify
from .design import ATTACKS, BATCHES, BUCKETED, SEEDS, design_cells, is_main, is_scaling


def configured_cells(runs):
    """Reject duplicates, unpaired trials and skipped seeds before computing means."""
    cells = defaultdict(dict)
    references = {}
    for row in runs:
        seed = row["seed"]
        key = tuple(row[k] for k in ("normalization", "bucket_size", "aggregator", "attack"))
        if seed in cells[key]:
            raise ValueError(f"Duplicate {key} seed {seed}")
        cells[key][seed] = row
        for name in ("pairing", "malicious_ids"):
            if name == "malicious_ids" and row["attack"] == "none":
                continue
            if references.setdefault((name, seed), row[name]) != row[name]:
                raise ValueError(f"Unpaired {name} for seed {seed} in {key}")
    wanted = set(product(design_cells(), SEEDS))
    found = {(k, seed) for k in cells for seed in cells[k]}
    if wanted != found:
        raise ValueError(f"Unexpected coverage: missing {sorted(wanted-found)[:3]}, extra {sorted(found-wanted)[:3]}")
    return cells


def trial(batch, task, run):
    c, score = task["config"], run["final_test"]
    plan = run["pairing"]["schedule"]
    bad = set(plan["malicious_ids"])
    failed = run["summary"]["diverged"]
    if failed and score["acc"] != 0.1:
        raise ValueError("Unexpected divergence score for " + task["id"])
    diagnostics = [r["diagnostics"] for r in run["history"] if not r["diverged"]]
    winners = [d["selected_ids"] for d in diagnostics if d.get("selected_ids")]
    steps = Counter(plan["local_steps"][ids[0]] for ids in winners
                    if len(ids) == 1 and ids[0] not in bad)
    cosines = [d["cosine"] for d in diagnostics if d["cosine"] is not None]
    ratios = [d["norm_ratio"] for d in diagnostics if d["norm_ratio"] is not None]
    return dict(id=task["id"], batch=batch, seed=c["seed"], normalization=c["norm_mode"],
                bucket_size=c["bucket_size"], aggregator=c["aggregator"], attack=c["attack"],
                split="main" if is_main(c) else "scaling", pairing=pairing_id(run),
                malicious_ids="|".join(map(str, sorted(bad))), diverged=int(failed),
                valid_rounds=len(diagnostics), accuracy=100*score["acc"],
                min_recall=None if failed else 100*min(score["per_class_recall"]),
                macro_f1=None if failed else 100*score["macro_f1"],
                negative_cosines=sum(v < 0 for v in cosines), cosine_rounds=len(cosines),
                norm_ratio=mean(ratios) if ratios else None,
                selected_with_attacker=sum(bool(bad.intersection(ids)) for ids in winners) if winners else None,
                **{f"step_{e}": steps[e] if c["aggregator"] == "krum" and c["bucket_size"] == 1 else None
                   for e in (1, 5, 9)})


def baseline(task, run):
    """Separate three-seed experiment: homogeneous clients, no attack, local lr 0.1."""
    c = task["config"]
    if not (any(ref["stage"] == "stage1" for ref in task["refs"]) and c["attack"] == "none"):
        return None
    if (c["system_mode"], c["eta_l"], c["eta_s"], c["num_malicious"], c["dropout_k"]) != ("homo", .1, 1, 0, 0):
        raise ValueError("Unexpected baseline settings")
    part = "IID" if c["partition_type"] == "iid" else f'Dir({c["alpha"]:g})'
    out = dict(id=task["id"], seed=c["seed"], partition=part, aggregator=c["aggregator"],
               accuracy=100*run["final_test"]["acc"], zeta2=run["summary"]["mean_zeta2"])
    if c["aggregator"] == "bulyan":
        counts = run["partition"]["label_counts"]
        ranked = sorted(range(30), key=lambda i: max(counts[i])/sum(counts[i]))
        history = [r["diagnostics"]["selected_ids"] for r in run["history"]]
        for j, group in enumerate(("low", "middle", "high")):
            clients = set(ranked[j*10:j*10+10])
            out[group] = 100*mean(len(clients.intersection(w))/len(clients) for w in history)
    return out


def collect(root):
    runs, controls, audit = [], [], {}
    seen = set()
    for name, (relative, snapshot) in BATCHES.items():
        folder, source = root / relative, root.parent / "deployed" / snapshot
        stats = verify(folder, require_complete=True, source=source if source.is_dir() else None)
        manifest = read_json(folder / "manifest.json")
        audit[name] = dict(states=stats["states"], verified=stats["verified"],
                           manifest_sha256=digest(folder / "manifest.json"),
                           checksums_sha256=digest(folder / "checksums.json"),
                           source_sha256=read_json(folder / "environment.json")["code_sha256"])
        for task in manifest["tasks"]:
            ident, c = task["id"], task["config"]
            if ident in seen:
                raise ValueError("Repeated ID across archives: " + ident)
            seen.add(ident)
            selected = is_main(c) or is_scaling(c)
            if not selected and not any(x["stage"] == "stage1" for x in task["refs"]):
                continue
            run = json.loads((folder / "raw_results" / (ident + ".json")).read_bytes())
            if selected:
                runs.append(trial(name, task, run))
            elif (record := baseline(task, run)) is not None:
                controls.append(record)
    expected = set(product(("IID", "Dir(0.5)", "Dir(0.1)"), ("mean", "median", "krum", "bulyan"), (42, 43, 44)))
    if len(controls) != len(expected) or {(r["partition"], r["aggregator"], r["seed"]) for r in controls} != expected:
        raise ValueError("Missing or duplicated homogeneous controls")
    return configured_cells(runs), controls, audit


def describe(cells):
    summary = {}
    for key in design_cells():
        rows = list(cells[key].values())
        completed = [r for r in rows if not r["diverged"]]
        value = dict(zip(("normalization", "bucket_size", "aggregator", "attack"), key))
        value.update(n=len(rows), diverged=len(rows)-len(completed), measured_n=len(completed),
                     accuracy=mean(r["accuracy"] for r in rows), sd=stdev(r["accuracy"] for r in rows),
                     zero_recall=sum(r["min_recall"] == 0 for r in completed) if completed else None)
        for field in ("min_recall", "macro_f1"):
            value[field] = mean(r[field] for r in completed) if completed else None
        for field in ("valid_rounds", "negative_cosines", "cosine_rounds", "selected_with_attacker",
                      "step_1", "step_5", "step_9"):
            observed = [r[field] for r in rows if r[field] is not None]
            value[field] = sum(observed) if observed else None
        summary[key] = value
    return summary


def paired(left, right):
    if set(left) != set(right) or len(left) < 2:
        raise ValueError("Need matched seed sets")
    delta = [left[s]["accuracy"] - right[s]["accuracy"] for s in sorted(left)]
    n = len(delta)
    d = mean(delta)
    margin = t.ppf(.975, n-1) * stdev(delta) / n**.5
    return dict(n=n, wins=sum(x > 0 for x in delta), delta_pp=d,
                low_pp=float(d-margin), high_pp=float(d+margin),
                left_diverged=sum(r["diverged"] for r in left.values()),
                right_diverged=sum(r["diverged"] for r in right.values()))


def contrasts(cells):
    effects = {}
    for attack in ATTACKS:
        def compare(label, lhs, rhs):
            if lhs in cells and rhs in cells:
                effects[label, attack] = dict(contrast=label, attack=attack, **paired(cells[lhs], cells[rhs]))
        for agg in BUCKETED:
            compare("bucket_" + agg, ("standard", 2, agg, attack), ("standard", 1, agg, attack))
        compare("centered_minus_norm", ("standard", 1, "centered_clipping", attack),
                ("standard", 1, "norm_clipping", attack))
        for left, right in (("capped", "standard"), ("standard", "raw")):
            compare(f"{left}_minus_{right}", (left, 1, "krum", attack), (right, 1, "krum", attack))
    return effects
