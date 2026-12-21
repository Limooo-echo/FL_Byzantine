"""Coverage, pairing, failure semantics and the current training/report contract."""
from dataclasses import asdict
import unittest

from reporting.analysis import configured_cells, paired, trial
from reporting.design import (AGGREGATORS, ATTACKS, SEEDS, design_cells, is_history, is_main,
                              is_scaling)
from run_experiments import configuration
from src import aggregators, attacks


class CurrentDesign(unittest.TestCase):
    def test_training_and_report_have_same_grid(self):
        self.assertEqual(tuple(AGGREGATORS), aggregators.AGGREGATORS)
        self.assertEqual(tuple(ATTACKS), attacks.ATTACKS)
        cells = list(design_cells())
        self.assertEqual(len(set(cells)), 46)
        self.assertEqual(len(cells), 46)
        main, extra = 0, 0
        for norm, size, agg, attack in cells:
            c = asdict(configuration(agg, attack, norm, size))
            if is_main(c):
                main += 1
            else:
                self.assertTrue(is_scaling(c))
                extra += 1
            self.assertFalse(is_main(dict(c, eta_l=0.1)))
            for historical in [dict(c, momentum_beta=.9), dict(c, attack="whitebox_copy_raw")]:
                self.assertTrue(is_history(historical))
                self.assertFalse(is_main(historical) or is_scaling(historical))
        self.assertEqual((main, extra), (40, 6))

    def test_detect_pairing_and_coverage_errors(self):
        rows = [dict(seed=s, normalization=norm, bucket_size=b, aggregator=agg,
                     attack=atk, pairing=str(s), malicious_ids="" if atk == "none" else "1|2")
                for norm, b, agg, atk in design_cells() for s in SEEDS]
        self.assertEqual(len(configured_cells(rows)), 46)
        for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [dict(rows[-1], pairing="different")],
                    rows[:-1] + [dict(rows[-1], malicious_ids="1|3")]):
            with self.assertRaises(ValueError):
                configured_cells(bad)

    def test_paired_direction_and_sign(self):
        a = {s: dict(accuracy=2*s, diverged=0) for s in SEEDS}
        b = {s: dict(accuracy=2*s-1, diverged=0) for s in reversed(SEEDS)}
        d = paired(a, b)
        self.assertEqual((d["wins"], d["delta_pp"], d["low_pp"], d["high_pp"]), (10, 1, 1, 1))
        b.pop(SEEDS[0])
        with self.assertRaises(ValueError):
            paired(a, b)

    def test_divergence_is_distinct_from_observed_ten_percent(self):
        cfg = asdict(configuration("mean", "min_max"))
        run = dict(pairing=dict(initial_params_sha256="a", partition_sha256="b",
                                schedule=dict(participants=[], local_steps=[], malicious_ids=[])),
                   history=[], summary={"diverged": True},
                   final_test=dict(acc=.1, per_class_recall=[0.]*10, macro_f1=.02))
        task = dict(config=cfg, id="abc")
        failed = trial("test", task, run)
        self.assertEqual(failed["accuracy"], 10)
        self.assertIsNone(failed["macro_f1"])
        self.assertIsNone(failed["min_recall"])
        run["summary"]["diverged"] = False
        measured = trial("test", task, run)
        self.assertEqual(measured["min_recall"], 0)
        self.assertEqual(measured["macro_f1"], 2)
