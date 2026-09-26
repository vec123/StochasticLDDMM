"""Bit-identical regression against goldens captured by capture_golden.py.

Run from the repository root:

    python -m unittest tests.regression.test_golden
"""

import os
import tempfile
import unittest

import torch

from tests.regression.scenarios import run_all

GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")


class GoldenRegression(unittest.TestCase):
    """Every scenario must reproduce its golden exactly: losses, trajectories, weights."""

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.results = run_all(tmp)

    def _golden(self, name):
        path = os.path.join(GOLDEN_DIR, f"{name}.pt")
        if not os.path.exists(path):
            self.skipTest(f"no golden for {name}; run capture_golden")
        return torch.load(path, weights_only=False)

    def assertSame(self, actual, expected, where):
        if expected is None or actual is None:
            self.assertIs(actual, expected, f"{where}: one side is None")
            return
        if isinstance(expected, dict):
            self.assertEqual(sorted(actual), sorted(expected), f"{where}: keys differ")
            for key in expected:
                self.assertSame(actual[key], expected[key], f"{where}.{key}")
            return
        if isinstance(expected, list):
            self.assertEqual(len(actual), len(expected), f"{where}: length differs")
            for i, (a, e) in enumerate(zip(actual, expected)):
                self.assertSame(a, e, f"{where}[{i}]")
            return
        if torch.is_tensor(expected):
            self.assertEqual(actual.shape, expected.shape, f"{where}: shape differs")
            if not torch.equal(actual, expected):
                diff = (actual - expected).abs().max().item()
                self.fail(f"{where}: max abs difference {diff:.3e}")
            return
        self.assertEqual(actual, expected, where)

    def test_scenarios_match_golden(self):
        for name, result in self.results.items():
            with self.subTest(scenario=name):
                self.assertSame(result, self._golden(name), name)

    def test_chunked_apply_matches_whole(self):
        # Equal up to round-off only, not bitwise: a Linear layer on 50 rows and on
        # 86 rows can take different BLAS kernels, which differ in the last ulp.
        result = self.results["pair_tv_forward"]
        torch.testing.assert_close(result["apply_chunked"], result["apply_whole"],
                                   rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
