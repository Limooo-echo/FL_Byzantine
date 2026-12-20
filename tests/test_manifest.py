"""Offline checks of workload, reuse, pairing and validation-only model selection."""
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts.build_manifest import (ALL, NEW, ROOT, STANDARD, ExperimentConfig, build_manifest,
                                    config_id)


class ManifestTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = build_manifest("cpu")
        cls.tasks = cls.manifest["tasks"]
        cls.stages = defaultdict(list)
        for task in cls.tasks:
            for ref in task["refs"]:
                cls.stages[ref["stage"]].append(task)

    def test_counts_and_priority(self):
        self.assertEqual(self.manifest["priority_counts"],
                         dict(P1=60, P2=87, P3=288, P4=203, P5=96, P6=69))
        self.assertEqual(self.manifest["stage_counts"], dict(
            A=18, B=12, C=18, D=6, E=6, main=96, stage1=108, stage2=144, stage3_preview=120,
            F1=3, F2=200, F3=48, F4=48, F5=42, F6=24, F7=9))
        self.assertEqual(len(self.tasks), 803)
        self.assertEqual(len({t["id"] for t in self.tasks}), len(self.tasks))
        ps = [t["priority"] for t in self.tasks]
        self.assertEqual(ps, sorted(ps))
        mid = {t["id"] for s in ("stage1", "stage2", "stage3_preview") for t in self.stages[s]}
        core = {t["id"] for s in "ABCDE" for t in self.stages[s]}
        self.assertEqual((len(mid), len(mid & core), len(mid | core)), (324, 33, 351))
        self.assertEqual(len(mid | core | {t["id"] for t in self.stages["main"]}), 435)
        self.assertEqual(len(mid & {t["id"] for t in self.stages["F5"]}), 6)

    def test_existing_midterm_tables_are_covered_exactly(self):
        fields = ("partition_type", "alpha", "system_mode", "step_norm", "dropout_k",
                  "purpose", "eta_s_scale", "aggregator", "attack", "num_malicious")
        for stage in ("stage1", "stage2", "stage3_preview"):
            original = json.loads((ROOT / "results" / stage / "summary.json").read_bytes())
            expected = {tuple(row[k] for k in fields): row["n_seeds"] for row in original}
            actual = Counter()
            for task in self.stages[stage]:
                ref, = [r for r in task["refs"] if r["stage"] == stage]
                setup = dict(task["config"], **ref)
                actual[tuple(setup[k] for k in fields)] += 1
            self.assertEqual(actual, expected, stage)

    def test_reproducible_configs_and_bounds(self):
        self.assertEqual(self.manifest, build_manifest("cpu"))
        for task in self.tasks:
            c = task["config"]
            self.assertEqual(task["id"], config_id(c))
            self.assertEqual(c["device"], "cpu")
            self.assertTrue(c["record_diagnostics"])
            self.assertEqual(c["step_norm"], c["norm_mode"] != "raw")
            self.assertEqual(c, asdict(ExperimentConfig(**c)))
            if c["aggregator"] == "krum":
                self.assertGreater((c["num_clients"] - c["dropout_k"]) // c["bucket_size"],
                                   2 * c["byzantine_bound"] + 2)
            self.assertEqual(c["attack"] == "none", c["num_malicious"] == 0)

    def test_equal_comparisons(self):
        for stage, seeds, methods, n_conditions in (
                ("main", range(42, 45), STANDARD, 4), ("F2", range(45, 55), ALL, 2)):
            grouped = Counter()
            for t in self.stages[stage]:
                c = t["config"]
                self.assertEqual((c["alpha"], c["eta_l"], c["eta_s"], c["system_mode"]),
                                 (0.1, 0.05, 1.0, "hetero"))
                grouped[(c["seed"], t["method"])] += 1
            self.assertEqual(dict(grouped), {(s, m): n_conditions for s in seeds for m in methods})
        for seed in range(42, 45):
            self.assertEqual({t["config"]["seed"] for t in self.tasks[(seed-42)*20:(seed-41)*20]}, {seed})
        for t in self.stages["stage2"]:
            c = t["config"]
            ref, = [r for r in t["refs"] if r["stage"] == "stage2"]
            self.assertEqual(c["eta_s"], ref["eta_s_scale"])
            expected = 0.05 if c["system_mode"] == "hetero" and t["method"] == "krum_standard" else 0.1
            self.assertEqual(c["eta_l"], expected)
        self.assertNotIn("bucket_krum", {t["method"] for t in self.stages["F5"]})

    def test_tuning_holdout_and_failure_handling(self):
        tuning = build_manifest("cpu", add_tuning=True)
        self.assertEqual(tuning["n_tasks"], 823)
        self.assertEqual(tuning["stage_counts"]["F8_tune"], 24)
        raw = {}
        for task in tuning["tasks"]:
            if not any(r["stage"] == "F8_tune" for r in task["refs"]):
                continue
            c = task["config"]
            self.assertEqual((c["seed"], c["attack"]), (42, "none"))
            # The mock test accuracy deliberately ranks the grid in reverse.
            score = 0.9 if c["eta_l"] == 0.1 and c["eta_s"] == 0.5 else 0.2
            raw[task["id"]] = dict(config=c, summary=dict(diverged=False), final_val=dict(acc=score),
                                   history=[dict(round=i+1) for i in range(100)], final_test=dict(acc=1-score))

        def read(path):
            if path.parent == Path("mock_results"):
                return json.dumps(raw[path.stem]).encode()
            return path.read_bytes()

        with patch("scripts.build_manifest.load", side_effect=read):
            results = build_manifest("cpu", select_tuning=Path("mock_results"))
            self.assertEqual(len(results["tasks"]), 871)
            self.assertEqual(set(results["F8_winners"]), set(NEW))
            evaluation = results["tasks"][823:]
            self.assertEqual({t["config"]["seed"] for t in evaluation}, {55, 56, 57})
            for task in evaluation:
                c = task["config"]
                self.assertEqual((c["eta_l"], c["eta_s"]), (0.1, 0.5))
            next(iter(raw.values()))["history"].pop()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                build_manifest("cpu", select_tuning=Path("mock_results"))
