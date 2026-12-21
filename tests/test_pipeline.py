"""Regression checks for the archived training design and the server pipeline."""
import hashlib
import unittest

import torch

from scripts.build_strong_attacks import build
from src.aggregators import agg_centered_clipping, agg_krum
from src.config import ExperimentConfig
from src.server import Server


class PipelineTests(unittest.TestCase):
    def test_deployed_strong_attack_ids(self):
        tasks = build()["tasks"]
        self.assertEqual(len(tasks), 260)
        # Fingerprint of ordered configuration IDs in the server's 21 December manifest.
        ids = "\n".join(t["id"] for t in tasks).encode()
        self.assertEqual(hashlib.sha256(ids).hexdigest(),
                         "ee406f4fe9e1482e996f0c57b70f5224e0c27337c89b23ae213d548a775a8684")

    def test_normalize_then_bucket_then_reduce(self):
        uploads = torch.randn(30, 4, generator=torch.Generator().manual_seed(17))
        parameters = torch.arange(4, dtype=uploads.dtype)
        steps = [1, 5, 9] * 10
        for mode, factors in (("raw", [1., 1., 1.]), ("standard", [5., 1., 5/9]),
                              ("capped", [2.5, 1., 5/9])):
            with self.subTest(mode=mode):
                cfg = ExperimentConfig(norm_mode=mode, aggregator="krum", bucket_size=2,
                                       eta_s=0.5, record_diagnostics=True)
                result = Server(cfg).step(parameters, uploads, steps, round_index=3)
                expected = uploads * torch.tensor(factors * 10)[:, None]
                torch.testing.assert_close(result.inputs, expected)
                grouped = expected[result.bucket_order].reshape(15, 2, 4).mean(dim=1)
                delta = agg_krum(grouped, 6)
                torch.testing.assert_close(result.update, delta)
                torch.testing.assert_close(result.parameters, parameters + 0.5 * delta)
                self.assertEqual(len(result.trace["krum_scores"]), 15)
                self.assertGreaterEqual(result.elapsed_ms, 0.)

    def test_center_and_nonfinite_inputs(self):
        server = Server(ExperimentConfig(aggregator="centered_clipping"))
        x = torch.tensor([[1.], [3.], [22.]])
        first = server.step(torch.zeros(1), x, [5] * 3, 1)
        second = server.step(first.parameters, 2 * x, [5] * 3, 2)
        torch.testing.assert_close(second.update, agg_centered_clipping(2 * x, center=first.update))
        failure = server.step(second.parameters, x * float("inf"), [5] * 3, 3)
        self.assertIsNone(failure.parameters)
        self.assertIsNone(failure.elapsed_ms)
        self.assertIs(server.center, second.update)
