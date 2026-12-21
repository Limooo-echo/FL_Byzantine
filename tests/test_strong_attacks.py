"""Unit and integration tests for ALIE and closed-form Min-Max attacks."""

import unittest
import torch

from src.aggregators import step_normalize
from src.attacks import ALIE_Z, apply_attack
from src.fl_trainer import ExperimentConfig, run_experiment


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(28 * 28, 10))

    def forward(self, x):
        return self.net(x)


def synthetic_data():
    g = torch.Generator().manual_seed(0)
    return dict(
        train_x=torch.randn(180, 1, 28, 28, generator=g),
        train_y=torch.arange(180) % 10,
        val_x=torch.randn(30, 1, 28, 28, generator=g),
        val_y=torch.arange(30) % 10,
        test_x=torch.randn(30, 1, 28, 28, generator=g),
        test_y=torch.arange(30) % 10,
    )


class TestStrongAttacks(unittest.TestCase):
    def test_alie_formula_and_stepnorm_invariance(self):
        g = torch.Generator().manual_seed(123)
        updates = torch.randn(12, 32, generator=g)
        steps = [1, 5, 9] * 4
        mask = torch.tensor([i < 3 for i in range(12)])
        for cap in (None, 2.5):
            attacked, target = apply_attack("alie", updates, steps, mask, True, e_ref=5.0, norm_cap=cap)
            self.assertIsNone(target)
            normed = step_normalize(attacked, steps, e_ref=5.0, cap=cap)
            honest = step_normalize(updates, steps, e_ref=5.0, cap=cap)[~mask]
            expected = honest.mean(dim=0) - ALIE_Z * torch.sign(honest.mean(dim=0)) * honest.std(dim=0, unbiased=False)
            for row in range(3):
                self.assertTrue(torch.allclose(normed[row], expected, atol=1e-5, rtol=1e-5))
            # Honest rows must be untouched
            self.assertTrue(torch.equal(attacked[~mask], updates[~mask]))

    def test_minmax_exact_diameter_and_direction(self):
        g = torch.Generator().manual_seed(456)
        updates = torch.randn(15, 48, generator=g)
        steps = [1, 5, 9] * 5
        mask = torch.tensor([i in {0, 4, 11} for i in range(15)])
        for cap in (None, 2.5):
            attacked, target = apply_attack("min_max", updates, steps, mask, True, e_ref=5.0, norm_cap=cap)
            self.assertIsNone(target)
            normed = step_normalize(attacked, steps, e_ref=5.0, cap=cap)
            honest = step_normalize(updates, steps, e_ref=5.0, cap=cap)[~mask]
            mu = honest.mean(dim=0)
            # Honest diameter
            dists = torch.cdist(honest, honest, p=2)
            diam = float(dists.max())
            for row in (0, 4, 11):
                u_atk = normed[row]
                # Exact diameter saturation
                max_to_honest = float((honest - u_atk).norm(dim=1).max())
                self.assertAlmostEqual(max_to_honest, diam, places=4)
                # Strictly along mu - gamma * mu/||mu||
                diff = u_atk - mu
                cos = float(torch.dot(diff, -mu) / (diff.norm() * mu.norm()))
                self.assertAlmostEqual(cos, 1.0, places=4)
            self.assertTrue(torch.equal(attacked[~mask], updates[~mask]))

    def test_integration_with_diagnostics(self):
        data = synthetic_data()
        for attack in ("alie", "min_max"):
            for agg, bkt, beta, nmode in [
                ("krum", 1, 0.0, "standard"),
                ("krum", 1, 0.0, "capped"),
                ("bulyan", 1, 0.0, "standard"),
                ("krum", 2, 0.0, "standard"),
                ("centered_clipping", 1, 0.0, "standard"),
                ("norm_clipping", 1, 0.0, "standard"),
                ("krum", 1, 0.9, "standard"),
            ]:
                cfg = ExperimentConfig(
                    partition_type="dirichlet", alpha=0.1, system_mode="hetero",
                    norm_mode=nmode, step_norm=True, attack=attack,
                    num_malicious=6, byzantine_bound=6, aggregator=agg,
                    num_clients=30, num_rounds=2, batch_size=4, eta_l=0.05,
                    eta_s=1.0, bucket_size=bkt, momentum_beta=beta,
                    record_diagnostics=True, seed=42, device="cpu",
                )
                res = run_experiment(cfg, data=data, model_factory=SmallModel)
                self.assertFalse(res["summary"]["diverged"])
                self.assertEqual(len(res["history"]), 2)
                self.assertIn("diagnostics", res["history"][0])


if __name__ == "__main__":
    unittest.main()
