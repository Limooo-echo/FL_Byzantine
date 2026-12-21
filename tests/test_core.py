"""Run with python -m unittest discover -s tests -v."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.aggregators import agg_bulyan, agg_krum, agg_mean, agg_median, aggregate, step_normalize
from src.attacks import apply_attack
from src.data import partition_dirichlet, partition_iid, stratified_split, summarize_partition
from src.fl_trainer import ExperimentConfig, make_schedule, run_experiment
from src.metrics import compute_aggregation_error, compute_gradient_heterogeneity, evaluate_model
from src.model import TwoLayerCNN, get_flat_params, set_flat_params
from scripts.legacy.midterm import run_cached, stage_configs, summarize

# Small tensor kernels are much faster with one thread on development laptops.
torch.set_num_threads(1)


class AggregatorTests(unittest.TestCase):
    def test_krum_scalar_exercises(self):
        # For [-2,6,10,0], two-neighbor scores are [68,52,116,40].
        U = torch.tensor([[-2.], [6.], [10.], [0.]])
        self.assertEqual(agg_krum(U, 0).item(), 0)
        # Two-neighbor scores: [5,2,5,13,19405]; choose 1.
        U = torch.tensor([[0.], [1.], [2.], [3.], [100.]])
        self.assertEqual(agg_krum(U, 1).item(), 1)
        with self.assertRaises(ValueError):
            agg_krum(U[:4], 1)

    def test_median(self):
        self.assertEqual(agg_median(torch.tensor([[0.], [2.], [1000.]])).item(), 2)
        U = torch.tensor([[-1000., 8.], [0., 2.], [2., 0.], [1000., -4.]])
        torch.testing.assert_close(agg_median(U), torch.tensor([1., 1.]))
        torch.testing.assert_close(agg_median(-U), -agg_median(U))

    def test_bulyan(self):
        with self.assertRaises(ValueError):
            agg_bulyan(torch.zeros(26, 2), 6)
        # Krum selects rows [2,3,1,4,0], then the closest three average to 2.
        x = torch.tensor([0., 1., 2., 3., 4., 5., 100.])
        self.assertEqual(agg_bulyan(x[:, None], 1).item(), 2)
        torch.testing.assert_close(agg_bulyan(torch.stack((x, 2 * x), 1), 1), torch.tensor([2., 4.]))
        U = torch.cat((torch.ones(21, 2), torch.full((6, 2), 1e6)))
        torch.testing.assert_close(agg_bulyan(U, 6), torch.ones(2))
        torch.testing.assert_close(agg_bulyan(U, 0), agg_mean(U))

    def test_normalization_and_dispatch(self):
        U = torch.tensor([[1., 2.], [5., 10.], [9., 18.]])
        torch.testing.assert_close(step_normalize(U, [1, 5, 9]), torch.tensor([[5., 10.]]).repeat(3, 1))
        result, ms = aggregate("median", U, 0)
        torch.testing.assert_close(result, U[1])
        self.assertGreaterEqual(ms, 0)
        with self.assertRaises(ValueError):
            step_normalize(U, [0, 5, 9])


class PartitionTests(unittest.TestCase):
    def test_exact_capacities_and_skewness(self):
        targets = np.repeat(np.arange(10), 5400)
        skew = {"iid": [], 0.5: [], 0.1: []}
        for seed in (42, 43, 44):
            partitions = {"iid": partition_iid(targets, seed=seed),
                          0.5: partition_dirichlet(targets, alpha=0.5, seed=seed),
                          0.1: partition_dirichlet(targets, alpha=0.1, seed=seed)}
            for name, clients in partitions.items():
                self.assertTrue(all(len(c) == 1800 for c in clients))
                joined = np.concatenate(clients)
                np.testing.assert_array_equal(np.sort(joined), np.arange(54000))
                np.testing.assert_array_equal(np.bincount(targets[joined]), np.full(10, 5400))
                skew[name].append(summarize_partition(clients, targets)["dominant_fraction_mean"])
        self.assertLess(np.mean(skew["iid"]), np.mean(skew[0.5]))
        self.assertLess(np.mean(skew[0.5]), np.mean(skew[0.1]))
        a = partition_dirichlet(targets, alpha=0.1, seed=42)
        b = partition_dirichlet(targets, alpha=0.1, seed=42)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)

    def test_stratified_holdout(self):
        labels = np.repeat(np.arange(10), 6000)
        train, val = stratified_split(labels, 42)
        np.testing.assert_array_equal(np.bincount(labels[train]), np.full(10, 5400))
        np.testing.assert_array_equal(np.bincount(labels[val]), np.full(10, 600))
        self.assertEqual(len(np.intersect1d(train, val)), 0)


class AttackTests(unittest.TestCase):
    def test_copy_spaces(self):
        raw = torch.tensor([[1., 0.], [0., 2.], [-3., 1.], [7., 4.], [5., 7.], [2., 1.]])
        steps = [1, 5, 9, 1, 5, 9]
        mask = torch.tensor([False, False, False, True, True, True])
        normal = step_normalize(raw, steps)
        attacked, target = apply_attack("whitebox_copy_norm", raw, steps, mask, True)
        expected_target = int((normal[:3] - normal[:3].mean(0)).square().sum(1).argmax())
        self.assertEqual(target, expected_target)
        torch.testing.assert_close(step_normalize(attacked, steps)[mask], normal[target].expand(3, -1))
        torch.testing.assert_close(attacked[~mask], raw[~mask], rtol=0, atol=0)
        naive, target = apply_attack("whitebox_copy_raw", raw, steps, mask, True)
        normalized_naive = step_normalize(naive, steps)
        for i in (3, 4, 5):
            if steps[i] != steps[target]:
                self.assertFalse(torch.allclose(normalized_naive[i], normal[target]))
        for attack in ("whitebox_copy_norm", "whitebox_copy_raw"):
            copied, target = apply_attack(attack, raw, steps, mask, False)
            torch.testing.assert_close(copied[mask], raw[target].expand(3, -1))

    def test_sign_flip_and_none(self):
        raw = torch.tensor([[1.], [3.]])
        flipped, _ = apply_attack("sign_flip", raw, [5, 5], [False, True], False)
        torch.testing.assert_close(flipped, torch.tensor([[1.], [-15.]]))
        clean, _ = apply_attack("none", raw, [5, 5], [False, True], True)
        torch.testing.assert_close(clean, raw)


class MetricTests(unittest.TestCase):
    def test_exact_gradient_heterogeneity(self):
        torch.manual_seed(1)
        model = nn.Linear(2, 10)
        x, y = torch.randn(7, 2), torch.tensor([0, 1, 2, 3, 4, 5, 6])
        clients = [np.arange(3), np.arange(3, 7)]
        gradients = []
        for indices in clients:
            loss = F.cross_entropy(model(x[indices]), y[indices])
            gradients.append(torch.cat([g.flatten() for g in torch.autograd.grad(loss, model.parameters())]))
        stacked = torch.stack(gradients)
        expected = float((stacked - stacked.mean(0)).square().sum(1).mean())
        actual = compute_gradient_heterogeneity(model, x, y, clients, [0, 1], batch_size=2)
        self.assertAlmostEqual(actual, expected, places=6)
        self.assertTrue(model.training)
        error, dispersion = compute_aggregation_error(torch.tensor([2., 0.]), torch.tensor([[0., 0.], [2., 0.]]))
        self.assertAlmostEqual(error, 1)
        self.assertAlmostEqual(dispersion, 1)

    def test_prediction_metrics(self):
        logits = torch.eye(10) * 10
        result = evaluate_model(nn.Identity(), logits, torch.arange(10), batch_size=3)
        self.assertEqual(result["acc"], 1)
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["per_class_recall"], [1.] * 10)

    def test_cnn_and_parameter_roundtrip(self):
        torch.manual_seed(0)
        model = TwoLayerCNN()
        self.assertEqual(model(torch.zeros(2, 1, 28, 28)).shape, (2, 10))
        self.assertFalse(any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()))
        original = get_flat_params(model)
        set_flat_params(model, original + 1)
        torch.testing.assert_close(get_flat_params(model), original + 1)


class IntegrationTests(unittest.TestCase):
    def test_two_round_pairing_dropout_and_metrics(self):
        torch.manual_seed(10)
        x, y = torch.randn(120, 2), torch.arange(120) % 10
        data = dict(train_x=x, train_y=y, val_x=x[:20], val_y=y[:20], test_x=x[20:40], test_y=y[20:40])
        config = ExperimentConfig(num_rounds=2, num_malicious=6, system_mode="hetero", step_norm=True,
                                  dropout_k=3, batch_size=4, zeta_eval_every=10)
        factory = lambda: nn.Linear(2, 10)
        with patch("urllib.request.urlretrieve", side_effect=AssertionError("No test downloads")):
            clean = run_experiment(config, data, factory)
            repeat = run_experiment(config, data, factory)
            attack = run_experiment(replace(config, attack="sign_flip"), data, factory)
            median = run_experiment(replace(config, aggregator="median"), data, factory)
        for other in (repeat, attack, median):
            self.assertEqual(clean["pairing"], other["pairing"])
        for left, right in zip(clean["history"], repeat["history"]):
            self.assertEqual({k: v for k, v in left.items() if k != "agg_time_ms"},
                             {k: v for k, v in right.items() if k != "agg_time_ms"})
        self.assertEqual(clean["history"][0]["train_loss"], attack["history"][0]["train_loss"])
        self.assertNotEqual(clean["final_test"]["loss"], attack["final_test"]["loss"])
        self.assertIn("zeta2", clean["history"][0])
        self.assertGreaterEqual(clean["history"][0]["zeta2"], 0)
        for result in (clean, attack, median):
            self.assertGreaterEqual(result["history"][-1]["zeta2"], 0)
            for row in result["history"]:
                self.assertEqual(row["num_participants"], 27)
                self.assertTrue(np.isfinite(row["agg_error_e"]))
                self.assertTrue(np.isfinite(row["honest_update_disp"]))
            expected_samples = sum(sum(result["pairing"]["schedule"]["local_steps"][i] for i in active) * 4
                                   for active in result["pairing"]["schedule"]["participants"])
            self.assertEqual(result["summary"]["cum_samples"], expected_samples)

    def test_schedule_and_stage_counts(self):
        config = ExperimentConfig(system_mode="hetero", num_malicious=6)
        schedule = make_schedule(config)
        self.assertEqual(sorted(schedule["local_steps"]), [1] * 10 + [5] * 10 + [9] * 10)
        smaller = make_schedule(replace(config, num_malicious=3))
        self.assertTrue(set(smaller["malicious_ids"]).issubset(schedule["malicious_ids"]))
        self.assertEqual(schedule["participants"], smaller["participants"])
        base = ExperimentConfig()
        self.assertEqual(len(list(stage_configs("stage1", base, [42, 43, 44], []))), 108)
        self.assertEqual(len(list(stage_configs("stage2", base, [42, 43, 44], []))), 96)
        self.assertEqual(len(list(stage_configs("stage3_preview", base, [42, 43, 44], []))), 120)

    def test_resume_without_loading_data(self):
        from pathlib import Path
        from uuid import uuid4
        # Ordinary workspace permissions also support Windows restricted tokens.
        directory = Path("tests") / ("test-output-" + uuid4().hex)
        directory.mkdir()
        try:
            config = ExperimentConfig(num_rounds=2)
            fake = dict(config=config.__dict__, history=[])
            with patch("scripts.legacy.midterm.load_fashion_mnist", return_value={}), \
                    patch("scripts.legacy.midterm.run_experiment", return_value=fake) as runner:
                run_cached(config, directory, False, {})
                self.assertEqual(runner.call_count, 1)
            with patch("scripts.legacy.midterm.load_fashion_mnist", side_effect=AssertionError("Must skip")):
                self.assertEqual(run_cached(config, directory, True, {}), fake)
        finally:
            for path in directory.iterdir():
                path.unlink()
            directory.rmdir()

    def test_summary_pairs_before_averaging(self):
        records = []
        for seed in (42, 43):
            for aggregator in ("mean", "median"):
                for f in (0, 6):
                    config = ExperimentConfig(seed=seed, aggregator=aggregator, num_malicious=f,
                                              attack="none" if f == 0 else "sign_flip")
                    accuracy = 0.8 + 0.01 * (seed - 42) + (0.05 if aggregator == "median" else 0) - (0.1 if f else 0)
                    result = dict(config=config.__dict__, final_test=dict(acc=accuracy, min_class_recall=0.5),
                                  summary=dict(mean_e_t=1, mean_zeta2=2, mean_agg_time_ms=3))
                    records.append(dict(result=result, purpose="primary", eta_s_scale=1.0))
        rows = summarize(records)
        attacked = next(r for r in rows if r["aggregator"] == "median" and r["attack"] == "sign_flip")
        self.assertAlmostEqual(attacked["Acc_clean"], 85.5)
        self.assertAlmostEqual(attacked["Acc_attack"], 75.5)
        self.assertAlmostEqual(attacked["Delta_atk"], 10)
        self.assertAlmostEqual(attacked["Delta_atk_std"], 0)
        self.assertAlmostEqual(attacked["Gap_to_CleanMean"], 5)


if __name__ == "__main__":
    unittest.main()
