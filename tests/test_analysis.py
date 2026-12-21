"""Reporting regression cases using small synthetic schedules, never a downloaded dataset."""
import csv
from contextlib import contextmanager
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np
from torch import nn
import torch

from scripts.legacy.analyze_selection import analyze, profile
from scripts.build_manifest import build_manifest
from scripts.report_helpers import archive_tasks, write_json
from scripts.legacy.summarize_results import measure, match_refs, pair_effects, summarize
from scripts.legacy.whitebox import comparison_row, comparisons
from src.fl_trainer import ExperimentConfig, make_schedule, run_experiment


@contextmanager
def temporary_archive():
    # Use inherited workspace permissions for restricted Windows tokens.
    path = Path(__file__).parent / ("test-output-" + uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        for item in sorted(path.rglob("*"), reverse=True):
            if item.is_file():
                item.unlink()
            else:
                item.rmdir()
        path.rmdir()


def sample(task, acc=.6):
    """Tiny fixture with real pairing metadata. Avoid constructing model updates."""
    c = task["config"]
    schedule = make_schedule(ExperimentConfig(**c))
    selected = c["aggregator"] in ("krum", "bulyan")
    seed = c["seed"]
    partition = np.full((30, 10), 10, dtype=int)
    partition[0, 0] += 25
    history = []
    for i, active in enumerate(schedule["participants"], 1):
        d = {"active_ids": active, "norm_ratio": .8, "cosine": .2}
        f = len(set(active) & set(schedule["malicious_ids"]))
        if selected:
            d["selected_ids"] = active[:1]
        if c["aggregator"] == "bulyan":
            d.update(selected_ids=active[:2], coordinate_dim=4,
                     bulyan_coordinate_counts=[1, 3] + [0] * (len(active) - 2))
        if c["bucket_size"] > 1:
            d.update(clean_bucket_dispersion=.12, honest_input_dispersion=.2, contaminated_bucket_count=f)
        h = dict(round=i, diverged=False, diagnostics=d, agg_error_e=.9,
                 zeta2=.02, active_malicious_frac=f / len(active))
        history.append(h)
    return dict(config=c, history=history, pairing=dict(schedule=schedule,
                partition_sha256=str((seed, c["partition_type"], c["alpha"])),
                initial_params_sha256=str(seed)), partition=dict(label_counts=partition.tolist()),
                summary=dict(diverged=False), final_val=dict(acc=.5),
                final_test=dict(acc=acc, macro_f1=.6, per_class_recall=[acc] * 10, min_class_recall=.42))


def tiny_manifest():
    manifest = build_manifest(device="cpu")
    for t in manifest["tasks"]:
        t["config"]["num_rounds"] = 2
    return manifest


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = tiny_manifest()["tasks"]

    def task(self, stage, method, seed=42, attack="none"):
        return next(t for t in self.tasks if t["method"] == method and t["config"]["seed"] == seed
                    and t["config"]["attack"] == attack and any(r["stage"] == stage for r in t["refs"]))

    def test_conditional_and_unconditional_coordinates(self):
        task = self.task("B", "bulyan")
        tables = profile(task, sample(task))
        steps = next(d for d in tables["by_group"] if d["grouping"] == "steps")
        self.assertEqual(steps["selected"], 4)
        self.assertEqual(steps["exposure"], 60)
        self.assertAlmostEqual(steps["coord_given_candidate"], .5)
        self.assertAlmostEqual(steps["coord_unconditional"], 1/30)
        self.assertGreater(tables["by_class"][0]["selection_bias"], tables["by_class"][0]["coord_bias"])
        self.assertAlmostEqual(sum(r["selection_bias"] for r in tables["by_class"]), 0.)

    def test_malicious_and_absent_are_not_honest_selection_opportunities(self):
        t = self.task("F5", "krum_standard", attack="sign_flip")
        run = sample(t)
        bad = set(run["pairing"]["schedule"]["malicious_ids"])
        expected = 0
        for h in run["history"]:
            active = set(h["diagnostics"]["active_ids"])
            h["diagnostics"]["selected_ids"] = [min(bad & active)]
            expected += len(active - bad)
        tables = profile(t, run)
        self.assertEqual(sum(r["exposure"] for r in tables["by_group"] if r["grouping"] == "steps"), expected)
        self.assertEqual(tables["by_run"][0]["no_honest_rounds"], 2)
        self.assertEqual(tables["by_run"][0]["malicious_selection_share"], 1.)
        self.assertIsNone(tables["by_class"][0]["selection_bias"])

    def test_match_requires_pairing_and_full_config(self):
        clean = self.task("A", "krum_capped")
        attack = self.task("A", "krum_capped", attack="sign_flip")
        a = measure(clean, sample(clean, .72))
        b = measure(attack, sample(attack, .62))
        self.assertAlmostEqual(match_refs([a, b])[1]["Delta_atk"], 10)
        self.assertIsNone(match_refs([dict(a, norm_cap=3), b])[1]["Delta_atk"])
        self.assertIsNone(match_refs([dict(a, pairing="other"), b])[1]["Delta_atk"])
        self.assertIsNone(match_refs([dict(a, eta_l=.1), b])[1]["Delta_atk"])

    def test_paired_validation_by_seed(self):
        obs = []
        for seed in range(45, 55):
            for m in ("krum_standard", "krum_capped"):
                task = self.task("F2", m, seed=seed)
                obs.append(measure(task, sample(task, .7 if m == "krum_standard" else .7 + .001 * (seed - 44))))
        raw, effects = pair_effects(match_refs(obs))
        self.assertEqual(len(raw), 10)
        row = next(x for x in effects if x["metric"] == "Acc_attack")
        self.assertTrue(row["complete_validation"])
        self.assertAlmostEqual(row["delta_pp"], .55)
        self.assertLess(row["ci95_low_pp"], .55)
        self.assertGreater(row["ci95_high_pp"], .55)
        _, incomplete = pair_effects(match_refs(obs[:-1]))
        self.assertTrue(all(x["ci95_low_pp"] is None for x in incomplete))

    def test_missing_and_diverged(self):
        a = self.task("A", "krum_capped")
        b = self.task("A", "krum_capped", attack="sign_flip")
        result = sample(b, .10)
        result["history"] = result["history"][:1]
        result["history"][0]["diverged"] = True
        result["summary"].update(diverged=True, diverged_round=1)
        with temporary_archive() as p:
            write_json(p / "manifest.json", {"tasks": [a, b]})
            write_json(p / "raw_results" / (b["id"] + ".json"), result)
            self.assertEqual(summarize(p), {"missing": 1, "diverged": 1})
            analyze(p)
            with (p / "summaries/runs.csv").open() as f:
                row = next(csv.DictReader(f))
                self.assertEqual(float(row["Acc_attack"]), 10)
                for key in ("MinClassRecall", "MacroF1", "Delta_atk"):
                    self.assertEqual(row[key], "")
            with (p / "diagnostics/by_class.csv").open() as f:
                self.assertTrue(all(r["recall"] == "" for r in csv.DictReader(f)))

    def test_real_small_model_diagnostics(self):
        t = self.task("B", "bulyan")
        torch.set_num_threads(1)
        x, y = torch.randn(120, 2), torch.arange(120) % 10
        data = dict(train_x=x, train_y=y, val_x=x[:20], val_y=y[:20], test_x=x[20:40], test_y=y[20:40])
        cfg = ExperimentConfig(**dict(t["config"], batch_size=4))
        run = run_experiment(cfg, data, lambda: nn.Linear(2, 10))
        tables = profile(t, run)
        step = next(r for r in tables["by_group"] if r["grouping"] == "steps")
        self.assertEqual(step["selected"], 36)
        self.assertAlmostEqual(step["coord_given_candidate"], 6/18)
        self.assertAlmostEqual(step["coord_unconditional"], 6/30)

    def test_legacy_run_without_optional_fields(self):
        t = self.task("main", "mean")
        r = sample(t)
        for h in r["history"]:
            h.pop("diagnostics")
        self.assertEqual(profile(t, r)["by_run"][0]["n_selection_rounds"], 0)
        self.assertAlmostEqual(measure(t, r)["MacroF1"], 60)

    def supplement(self, stage, seed, attack, method="norm_clipping", scale=1.):
        source = self.task("main" if seed <= 44 else "F2", "mean", seed)
        config = dict(source["config"], aggregator=method, attack=attack,
                      num_malicious=0 if attack == "none" else 6, clip_radius_scale=scale)
        return dict(id=f"{stage}_{seed}_{attack}_{method}_{scale}", config=config,
                    method=method, refs=[dict(stage=stage)], priority="P10")

    def test_join_disjoint_archives_and_match_f2_clean(self):
        base = self.task("F2", "mean", seed=45)
        extra = self.supplement("F9", 45, "whitebox_copy_norm", "mean")
        with temporary_archive() as root:
            for dest, task, acc in ((root, base, .88), (root / "additional", extra, .68)):
                write_json(dest / "manifest.json", {"tasks": [task]})
                write_json(dest / "raw_results" / (task["id"] + ".json"), sample(task, acc))
            self.assertEqual(summarize(root), {"completed": 2})
            analyze(root)
            with (root / "summaries/runs.csv").open() as f:
                row = list(csv.DictReader(f))[1]
            self.assertEqual(row["clean_id"], base["id"])
            self.assertEqual(row["archive"], "additional")
            self.assertAlmostEqual(float(row["Delta_atk"]), 20)
            self.assertTrue(comparison_row(row, "validation"))
            self.assertFalse(comparison_row(row, "exploratory"))
            with (root / "diagnostics/by_run.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            write_json(root / "additional/manifest.json", {"tasks": [base]})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                list(archive_tasks(root))

    def test_norm_comparison_retains_divergence_counts(self):
        t = self.supplement("F10", 45, "sign_flip")
        m = self.task("F2", "mean", seed=45, attack="sign_flip")
        rows = [measure(t, sample(t, .7)), dict(measure(m, sample(m, .1)), diverged=1)]
        tables = comparisons(match_refs(rows))
        effect, = [r for r in tables["norm_clip_effects"] if r["n_pairs"]]
        self.assertEqual(effect["clip_diverged"], 0)
        self.assertEqual(effect["reference_diverged"], 1)
        self.assertAlmostEqual(effect["delta_pp"], 60)
        self.assertEqual(tables["norm_clip_pairs"][0]["reference_acc"], 10)

    def test_copy_pairing_by_seed_and_complete_validation_interval(self):
        rows = []
        for seed in range(42, 55):
            for a in ("whitebox_copy_norm", "whitebox_copy_raw"):
                task = self.supplement("F10", seed, a)
                acc = .62 if a == "whitebox_copy_raw" else .62 + (seed - 44) / 100.
                rows.append(measure(task, sample(task, acc)))
        for attack in ("whitebox_copy_norm", "whitebox_copy_raw"):
            task = self.supplement("F11", 42, attack, scale=.5)
            rows.append(measure(task, sample(task, .1)))
            self.assertFalse(comparison_row(rows[-1], "exploratory"))
        table = comparisons(match_refs(rows))
        self.assertEqual(len(table["whitebox_pairs"]), 13)
        early, final = [r for r in table["whitebox_effects"] if r["method"] == "norm_clipping"]
        self.assertEqual(early["n_pairs"], 3)
        self.assertIsNone(early["ci95_low_pp"])
        self.assertEqual(final["n_pairs"], 10)
        self.assertAlmostEqual(final["delta_pp"], 5.5)
        self.assertLess(final["ci95_low_pp"], 5.5)
        self.assertGreater(final["ci95_high_pp"], 5.5)
        rows[6]["attackers"] = "mismatched"
        partial = comparisons(match_refs(rows))["whitebox_effects"][-1]
        self.assertEqual(partial["n_pairs"], 9)
        self.assertIsNone(partial["ci95_low_pp"])

    def test_norm_clipping_shares(self):
        for attack in ("none", "sign_flip"):
            task = self.supplement("F10", 42, attack)
            r = sample(task)
            malicious = set(r["pairing"]["schedule"]["malicious_ids"])
            for h in r["history"]:
                d = h["diagnostics"]
                d["norm_clip_factors"] = [.4 if i in malicious else 1. for i in d["active_ids"]]
            summary = profile(task, r)["by_run"][0]
            self.assertEqual(summary["honest_clip_share"], 0.)
            self.assertEqual(summary["malicious_clip_share"], 1. if malicious else None)


if __name__ == "__main__":
    unittest.main()
