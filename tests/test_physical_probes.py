import unittest

import numpy as np

from features.physical_probes import RIDGE, fit_probes, quantities, r2, score_probes


class PhysicalProbeTests(unittest.TestCase):
    def test_readouts_match_direct_fit_and_use_discovery_feature(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(80, 4))
        x = rng.normal(size=(80, 3))
        target = 2 * z[:, 1] + 0.3 * z[:, 2] + rng.normal(size=80) * 0.1
        fitted = fit_probes(z[:50], x[:50], {"target": target[:50]})
        # Reverse the held-out relationship to verify selection is not repeated there.
        test_target = -target[50:]
        result = score_probes(z[50:], x[50:], {"target": test_target}, fitted)[0]
        self.assertEqual(result["feature"], 1)
        for i, data in enumerate((z, x), start=1):
            mean = data[:50].mean(axis=0)
            scale = data[:50].std(axis=0)
            train = (data[:50] - mean) / scale
            test = (data[50:] - mean) / scale
            coef = np.linalg.solve(train.T @ train + RIDGE * np.eye(train.shape[1]),
                                   train.T @ (target[:50] - target[:50].mean()))
            prediction = target[:50].mean() + test @ coef
            expected = 1 - np.square(test_target - prediction).sum() / np.square(
                test_target - test_target.mean()).sum()
            self.assertAlmostEqual(r2(result)[i], expected)

    def test_evaluation_masks_can_differ_from_discovery(self):
        z = np.arange(20, dtype=float).reshape(10, 2)
        targets = {"a": np.arange(10, dtype=float), "b": np.arange(10, dtype=float)}
        fitted = fit_probes(z[:6], z[:6], {key: value[:6] for key, value in targets.items()})
        evaluation = {"a": targets["a"][6:].copy(), "b": targets["b"][6:].copy()}
        evaluation["b"][0] = np.nan
        scores = score_probes(z[6:], z[6:], evaluation, fitted)
        self.assertEqual([score["n"] for score in scores], [4, 3])
        self.assertTrue(all(value > 0.99 for score in scores for value in r2(score)))

    def test_gradients_wrap_and_missing_centres_are_undefined(self):
        current = np.zeros((1, 2, 8, 8))
        current[0, 1, 0, 0] = 0.1
        result = quantities(current, current, current, 0.022, 0.059)
        self.assertAlmostEqual(result["Horizontal v gradient"][0, 0, 7], 0.05)
        self.assertAlmostEqual(result["Vertical v gradient"][0, 7, 0], 0.05)
        self.assertTrue(np.isnan(result["Distance to nearest centre"]).all())
        self.assertTrue(np.isnan(result["Distance to second centre"]).all())

    def test_patch_coverage_counts_all_spot_cells(self):
        current = np.zeros((1, 2, 16, 16))
        current[0, 1, 8, 8:10] = 0.3
        result = quantities(current, current, current, 0.022, 0.059)
        self.assertAlmostEqual(result["Spot coverage in 11×11 patch"][0, 8, 8], 2 / 121)


if __name__ == "__main__":
    unittest.main()
