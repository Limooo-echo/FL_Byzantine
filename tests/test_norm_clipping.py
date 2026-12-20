"""Fixed-radius per-client L2 clipping, including attack and dropout ordering."""

from dataclasses import asdict, replace
import json
import unittest

import torch
from torch import nn

from src.aggregators import NORM_CLIP_REFERENCE, agg_norm_clipping, aggregate
from src.fl_trainer import ExperimentConfig, run_experiment


class NormClippingTests(unittest.TestCase):
    def test_zero_inside_boundary_and_outside(self):
        rows = torch.tensor([[0., 0.], [-1., 2.], [3., 4.], [-6., 8.]], dtype=torch.float64)
        original = rows.clone()
        trace = {}
        mean = agg_norm_clipping(rows, 5., diagnostics=trace)
        self.assertEqual(trace, dict(clip_radius=5., norm_clip_factors=[1., 1., 1., .5]))
        expected = torch.tensor([[0., 0.], [-1., 2.], [3., 4.], [-3., 4.]], dtype=rows.dtype)
        torch.testing.assert_close(mean, expected.mean(dim=0))
        self.assertTrue(torch.equal(rows, original))
        for x, clipped in zip(rows, expected):
            actual = agg_norm_clipping(x[None], 5.)
            torch.testing.assert_close(actual, clipped)
            if x.norm() > 0:
                torch.testing.assert_close(actual / actual.norm(), x / x.norm())

    def test_matches_rowwise_formula_and_rejects_invalid_radii(self):
        rows = torch.randn(27, 10, generator=torch.Generator().manual_seed(42))
        for radius in (.05, 3., 100.):
            reference = torch.stack([x / max(1., float(x.norm()) / radius) for x in rows]).mean(0)
            torch.testing.assert_close(agg_norm_clipping(rows, radius), reference)
        for radius in (0., -1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                agg_norm_clipping(rows, radius)
            with self.assertRaises(ValueError):
                ExperimentConfig(aggregator="norm_clipping", clip_radius_scale=radius)

    def test_dispatch_uses_a_fixed_radius_and_no_center(self):
        rows = torch.tensor([[1., 0.], [2., 1.], [-2., 3.]])
        for scale in (.5, 1., 2.):
            trace = {}
            measured, elapsed = aggregate("norm_clipping", rows, 0, diagnostics=trace,
                                          center=rows[0], clip_iterations=10, clip_radius_scale=scale)
            self.assertEqual(trace["clip_radius"], NORM_CLIP_REFERENCE * scale)
            self.assertGreaterEqual(elapsed, 0.)
            torch.testing.assert_close(measured, agg_norm_clipping(rows, NORM_CLIP_REFERENCE * scale))

    def test_logged_factors_are_post_attack_and_aligned_with_active_ids(self):
        torch.set_num_threads(1)
        x = torch.randn(120, 2, generator=torch.Generator().manual_seed(42))
        y = torch.arange(120) % 10
        data = dict(train_x=x, train_y=y, val_x=x[:20], val_y=y[:20], test_x=x[20:40], test_y=y[20:40])
        base = ExperimentConfig(aggregator="norm_clipping", system_mode="hetero", norm_mode="standard",
                                dropout_k=3, num_malicious=6, num_rounds=2, batch_size=4,
                                eta_l=.05, record_diagnostics=True, clip_radius_scale=.5)
        self.assertEqual(base, ExperimentConfig(**json.loads(json.dumps(asdict(base)))))
        for attack in ("none", "sign_flip", "whitebox_copy_norm", "whitebox_copy_raw"):
            c = replace(base, attack=attack, num_malicious=0 if attack == "none" else 6)
            r = run_experiment(c, data, lambda: nn.Linear(2, 10))
            self.assertEqual(r["config"], asdict(c))
            json.dumps(r, allow_nan=False)
            schedule = r["pairing"]["schedule"]
            for h in r["history"]:
                d = h["diagnostics"]
                self.assertEqual(d["clip_radius"], NORM_CLIP_REFERENCE * .5)
                self.assertEqual(d["active_ids"], schedule["participants"][h["round"] - 1])
                self.assertEqual(len(d["norm_clip_factors"]), 27)
                self.assertNotIn("selected_ids", d)
                for i, client in enumerate(d["active_ids"]):
                    norm, factor = d["input_norms"][i], d["norm_clip_factors"][i]
                    if attack == "sign_flip":
                        multiplier = -5. if client in schedule["malicious_ids"] else 1.
                        expected = abs(multiplier) * d["raw_norms"][i] * 5 / schedule["local_steps"][client]
                        self.assertAlmostEqual(norm, expected, delta=1e-5)
                    self.assertAlmostEqual(factor, 1 / max(1., norm / d["clip_radius"]), delta=1e-6)
            quiet = run_experiment(replace(c, record_diagnostics=False), data, lambda: nn.Linear(2, 10))
            self.assertEqual(r["final_test"], quiet["final_test"])


if __name__ == "__main__":
    unittest.main()
