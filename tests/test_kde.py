"""Synthetic-only KDE checks; no official geometry, training, or GPU access."""

import hashlib
import json
import unittest

import numpy as np
from scipy.stats import gaussian_kde

from src.flow3d.baselines import densify_kde, object_seed
from src.flow3d.evaluation.metrics import chamfer_distance


class KDETests(unittest.TestCase):
    def setUp(self):
        self.points = np.random.default_rng(7).normal(size=(128, 3)) * [2, .5, .1]

    def test_scott_matches_scipy_and_preserves_observation(self):
        original = self.points.copy()
        actual, info = densify_kde(self.points, seed=42, return_info=True)
        stream = np.random.SeedSequence(42).spawn(2)[1]
        expected = gaussian_kde(self.points.T, bw_method="scott").resample(
            16384, seed=np.random.default_rng(stream)).T
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(self.points, original)
        self.assertEqual(actual.shape, (16384, 3))
        self.assertTrue(np.isfinite(actual).all())
        self.assertEqual(info["relative_jitter"], 0)
        self.assertAlmostEqual(info["bandwidth_factor"], len(self.points) ** (-1 / 7))
        json.dumps(info, allow_nan=False)

    def test_seed_contract_and_reproducibility(self):
        identity = "02958343/synthetic-car"
        payload = json.dumps([2026, "val", identity, 0], separators=(",", ":"))
        expected = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "little")
        self.assertEqual(object_seed(identity), expected)
        a = densify_kde(self.points, seed=expected)
        np.testing.assert_array_equal(a, densify_kde(self.points, seed=expected))
        self.assertFalse(np.array_equal(a, densify_kde(self.points, seed=expected + 1)))

    def test_planar_linear_and_nearly_singular_scans_use_bounded_jitter(self):
        for scan in (self.points * [1, 1, 0], self.points * [1, 0, 0],
                     self.points * [1, 1, 1e-12]):
            original = scan.copy()
            output, info = densify_kde(scan, seed=99, return_info=True)
            again, second_info = densify_kde(scan, seed=99, return_info=True)
            self.assertGreater(info["relative_jitter"], 0)
            self.assertLessEqual(info["relative_jitter"], 1e-3)
            self.assertTrue(np.isfinite(output).all())
            np.testing.assert_array_equal(output, again)
            np.testing.assert_array_equal(scan, original)
            self.assertEqual(info, second_info)

    def test_invalid_inputs_fail_explicitly(self):
        for scan in (np.zeros((8, 3)), np.zeros((3, 3)), np.ones((8, 2)),
                     np.full((8, 3), np.nan)):
            with self.assertRaises(ValueError):
                densify_kde(scan)
        for options in ({"n_points": 0}, {"n_points": True}, {"bandwidth": 0},
                        {"bandwidth": float("nan")}, {"bandwidth": "adaptive"},
                        {"seed": -1}):
            with self.assertRaises(ValueError):
                densify_kde(self.points, **options)
        with self.assertRaises(ValueError):
            object_seed("02958343/car", split="test")

    def test_custom_bandwidth_and_shared_metric(self):
        output, info = densify_kde(self.points, 64, bandwidth=.2, return_info=True)
        self.assertEqual(output.shape, (64, 3))
        self.assertEqual(info["bandwidth_factor"], .2)
        scores = chamfer_distance(output, self.points)
        self.assertTrue(all(np.isfinite(v) and v >= 0 for v in scores.values()))


if __name__ == "__main__":
    unittest.main()
