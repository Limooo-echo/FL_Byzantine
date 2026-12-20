"""Small deterministic checks for the final experiments, with no dataset downloads."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.aggregators import aggregate, agg_centered_clipping, bucket_means, step_normalize
from src.attacks import apply_attack
from src.diagnostics import _geometry
from src.fl_trainer import ExperimentConfig, momentum_uploads, run_experiment


class DefenseTests(unittest.TestCase):
    def test_capped_normalization_and_legacy_flags(self):
        steps = [1, 5, 9]
        updates = torch.ones(3, 1)
        scaled = step_normalize(updates, steps, cap=2.5)
        torch.testing.assert_close(scaled, torch.tensor([[2.5], [1.], [5/9]]))
        self.assertTrue(torch.equal(step_normalize(updates, steps, cap=5), step_normalize(updates, steps)))
        self.assertTrue(torch.equal(step_normalize(updates, [5] * 3, cap=2.5), updates))
        self.assertEqual(replace(ExperimentConfig(), step_norm=True).normalization, "standard")
        self.assertFalse(ExperimentConfig(step_norm=True, norm_mode="raw").step_norm)
        self.assertTrue(ExperimentConfig(norm_mode="capped").step_norm)
        for kwargs in (dict(norm_mode="invalid"), dict(norm_cap=0), dict(momentum_beta=1),
                       dict(clip_radius_scale=-1), dict(clip_iterations=0), dict(bucket_size=0)):
            with self.assertRaises(ValueError):
                ExperimentConfig(**kwargs)

    def test_capped_copy_inverse(self):
        x = torch.tensor([[1., 0.], [0., 4.], [-1., 0.], [0., 0.], [0., 0.], [0., 0.]])
        mask = torch.tensor([False] * 3 + [True] * 3)
        steps = [1, 5, 9] * 2
        u = step_normalize(x, steps, cap=2.5)
        attacked, target = apply_attack("whitebox_copy_norm", x, steps, mask, True, norm_cap=2.5)
        self.assertEqual(target, int((u[:3] - u[:3].mean(0)).norm(dim=1).argmax()))
        normalized = step_normalize(attacked, steps, cap=2.5)
        torch.testing.assert_close(normalized[mask], u[target].expand(3, -1))
        torch.testing.assert_close(normalized[~mask], u[~mask])

    def test_buckets_and_bounds(self):
        x = torch.arange(5.).unsqueeze(1)
        torch.testing.assert_close(bucket_means(x, [0, 4, 1, 2, 3], 2), torch.tensor([[2.], [1.5], [3.]]))
        ExperimentConfig(aggregator="krum", bucket_size=2)
        ExperimentConfig(aggregator="median", bucket_size=2, dropout_k=3)
        with self.assertRaises(ValueError):
            ExperimentConfig(aggregator="krum", bucket_size=2, dropout_k=3)
        with self.assertRaises(ValueError):
            bucket_means(x, [0] * 5, 2)

    def test_centered_clipping(self):
        x = torch.tensor([[0.], [2.], [120.]])
        d = {}
        v = agg_centered_clipping(x, iterations=1, diagnostics=d)
        self.assertEqual(d["clip_radius"], 2.)
        torch.testing.assert_close(v, torch.tensor([4/3]))
        v2 = agg_centered_clipping(x, center=torch.tensor([1.]), iterations=2)
        # The initial radius stays 1 in both iterations.
        torch.testing.assert_close(v2, torch.tensor([1 + 1/3 + 2/9]))
        torch.testing.assert_close(agg_centered_clipping(torch.zeros_like(x)), torch.zeros(1))

    def test_momentum_uses_global_ids_and_preserves_absent_state(self):
        memory = {}
        first = momentum_uploads(torch.tensor([[2.], [4.]]), [2, 8], .5, memory)
        second = momentum_uploads(torch.tensor([[2.]]), [8], .5, memory)
        third = momentum_uploads(torch.tensor([[6.], [8.]]), [8, 2], .5, memory)
        torch.testing.assert_close(first, torch.tensor([[1.], [2.]]))
        torch.testing.assert_close(second, torch.tensor([[2.]]))
        torch.testing.assert_close(third, torch.tensor([[4.], [4.5]]))

    def test_krum_and_bulyan_trace(self):
        for m in (27, 30):
            x = torch.randn(m, 25, generator=torch.Generator().manual_seed(123))
            trace = {}
            agg, _ = aggregate("krum", x, 6, diagnostics=trace)
            self.assertEqual(trace["selected_rows"], [trace["krum_scores"].index(min(trace["krum_scores"]))])
            torch.testing.assert_close(agg, x[trace["selected_rows"][0]])
            trace = {}
            measured, _ = aggregate("bulyan", x, 6, diagnostics=trace)
            plain, _ = aggregate("bulyan", x, 6)
            self.assertTrue(torch.equal(plain, measured))
            candidates = set(trace["selected_rows"])
            counts = trace["bulyan_coordinate_counts"]
            self.assertEqual(len(candidates), m - 12)
            self.assertEqual(sum(counts), (m - 24) * x.size(1))
            for i in set(range(m)) - candidates:
                self.assertEqual(counts[i], 0)

    def test_zero_geometry(self):
        self.assertIsNone(_geometry(torch.ones(3), torch.zeros(3))["norm_ratio"])
        self.assertIsNone(_geometry(torch.zeros(3), torch.ones(3))["cosine"])


class DiagnosticIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        x = torch.randn(120, 2, generator=torch.Generator().manual_seed(10))
        y = torch.arange(120) % 10
        cls.data = dict(train_x=x, train_y=y, val_x=x[:20], val_y=y[:20], test_x=x[20:40], test_y=y[20:40])
        cls.base = ExperimentConfig(num_rounds=2, system_mode="hetero", num_malicious=6, attack="sign_flip",
                                    aggregator="krum", norm_mode="standard", record_diagnostics=True, batch_size=4)

    def simulate(self, **changes):
        result = run_experiment(replace(self.base, **changes), self.data, lambda: nn.Linear(2, 10))
        json.dumps(result, allow_nan=False)
        return result

    def test_diagnostics_neutrality_and_shadow(self):
        for mode in ("raw", "standard", "capped"):
            detailed = self.simulate(norm_mode=mode, dropout_k=3)
            plain = self.simulate(norm_mode=mode, dropout_k=3, record_diagnostics=False)
            self.assertEqual(plain["final_test"], detailed["final_test"])
            self.assertEqual(plain["pairing"], detailed["pairing"])
            if mode != "capped":
                legacy = self.simulate(norm_mode=None, step_norm=mode == "standard", dropout_k=3)
                self.assertEqual(legacy["final_test"], detailed["final_test"])
            for h in detailed["history"]:
                d = h["diagnostics"]
                self.assertEqual(d["active_ids"], detailed["pairing"]["schedule"]["participants"][h["round"] - 1])
                self.assertEqual(len(d["raw_norms"]), 27)
                self.assertEqual(len(h["per_class_recall"]), 10)
                self.assertEqual(d["selected_ids"], [d["counterfactual_krum"][mode]])
                self.assertTrue(set(d["counterfactual_krum"].values()) <= set(d["active_ids"]))
                r, q = d["norm_ratio"], d["cosine"]
                self.assertAlmostEqual(h["agg_error_e"] ** 2, 1 + r * r - 2 * r * q, delta=2e-4)

    def test_bucket_diagnostics_match_permutations(self):
        median = self.simulate(bucket_size=2, aggregator="median")
        krum = self.simulate(bucket_size=2)
        self.assertEqual(median["pairing"], krum["pairing"])
        malicious = set(krum["pairing"]["schedule"]["malicious_ids"])
        for a, b in zip(median["history"], krum["history"]):
            d = b["diagnostics"]
            buckets = d["buckets"]
            self.assertEqual(buckets, a["diagnostics"]["buckets"])
            self.assertEqual(sorted(i for bucket in buckets for i in bucket), list(range(30)))
            self.assertEqual(d["selected_ids"], buckets[d["selected_bucket"]])
            self.assertEqual(d["contaminated_bucket_count"], sum(bool(malicious.intersection(g)) for g in buckets))
            self.assertEqual(d["clean_bucket_count"] + d["contaminated_bucket_count"], 15)

    def test_copy_targets_and_new_defenses(self):
        for settings in (dict(aggregator="centered_clipping"), dict(momentum_beta=.9),
                         dict(aggregator="bulyan", dropout_k=3), dict(norm_mode="capped")):
            for attack in ("whitebox_copy_norm", "whitebox_copy_raw"):
                run = self.simulate(attack=attack, **settings)
                schedule = run["pairing"]["schedule"]
                for h in run["history"]:
                    d = h["diagnostics"]
                    self.assertEqual(d["target_steps"], schedule["local_steps"][h["attack_target_client"]])
                    self.assertEqual(len(d["copy_factors"]), d["active_malicious_count"])
                    for expected, measured in zip(d["copy_factors"], d["observed_copy_factors"]):
                        self.assertAlmostEqual(expected, measured, delta=1e-5)
                    if "clip_radius" in d:
                        self.assertGreater(d["clip_radius"], 0)

    def test_numeric_failure_is_recorded(self):
        with patch("src.fl_trainer._local_train", return_value=(float("inf"), 4)):
            result = self.simulate()
        self.assertTrue(result["summary"]["diverged"])
        self.assertEqual(result["summary"]["diverged_round"], 1)
        self.assertNotIn("selected_ids", result["history"][0]["diagnostics"])


if __name__ == "__main__":
    unittest.main()
