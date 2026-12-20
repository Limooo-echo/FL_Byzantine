import unittest
from unittest.mock import patch
from pathlib import Path
from scripts.build_followup import build
from scripts.build_manifest import STANDARD, build_manifest
from src.fl_trainer import ExperimentConfig
from dataclasses import asdict
from collections import Counter
import json


class SupplementTests(unittest.TestCase):
    def test_prespecified_followup(self):
        original = build_manifest("cpu", add_tuning=True)
        with patch.object(Path,"read_bytes",return_value=json.dumps(original).encode()), \
                patch("scripts.build_followup.calibration",return_value={"n":3000}):
            m = build(Path("virtual"))
        self.assertEqual(m["stage_counts"], {"F9":160,"F10":52,"F11":24})
        self.assertEqual(len({t["id"] for t in m["tasks"]}),236)
        counts = Counter()
        for t in m["tasks"]:
            c = t["config"]
            self.assertEqual(asdict(ExperimentConfig(**c)),c)
            self.assertEqual(c["eta_l"],.05)
            self.assertEqual(c["norm_mode"],"standard")
            if t["priority"] == "P10":
                self.assertIn(t["method"], STANDARD)
                self.assertIn(c["attack"],("whitebox_copy_norm","whitebox_copy_raw"))
                counts[c["seed"],t["method"]] += 1
            else:
                self.assertEqual(c["aggregator"],"norm_clipping")
                if t["priority"] == "P9":
                    self.assertEqual(c["clip_radius_scale"],1.0)
                else:
                    self.assertIn(c["seed"],(42,43,44))
                    self.assertIn(c["clip_radius_scale"],(.5,2.))
        self.assertEqual(counts,{(s,m):2 for s in range(45,55) for m in STANDARD})
