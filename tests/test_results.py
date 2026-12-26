"""Check the published LunarLander comparison without any RL dependencies."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.lunarlander import POLICIES, ROOT, load_returns, paired_rows, policy_rows


class ResultsTest(unittest.TestCase):
    def test_published_tables_match_episode_data(self):
        returns = load_returns(ROOT / "Lab6" / "results.json")
        for name, rows in [("paired", paired_rows(returns)), ("policies", policy_rows(returns))]:
            with self.subTest(table=name):
                with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8") as file:
                    self.assertEqual(list(csv.reader(file)), [list(map(str, row)) for row in rows])

    def test_resampling_keeps_environment_seeds_paired(self):
        # The policies vary widely, but the per-seed difference is always three.
        returns = {name: np.array([-90, 3, 100, 250]) for name in POLICIES}
        returns["dt_medium"] = returns["bc_medium"] + 3
        pair = next(row for row in paired_rows(returns) if row[:2] == ("dt_medium", "bc_medium"))
        self.assertEqual(pair[3:], ("3.00", "3.00", "3.00", 4, 0))

    def test_inconsistent_episode_order_is_detected(self):
        saved = json.loads((ROOT / "Lab6" / "results.json").read_text(encoding="utf-8"))
        saved["policies"]["dt_medium"]["returns"].reverse()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "misaligned.json"
            path.write_text(json.dumps(saved), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "dt_medium_minus_"):
                load_returns(path)
