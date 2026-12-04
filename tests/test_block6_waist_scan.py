import unittest
from unittest.mock import patch

import numpy as np

from division.block6_waist_scan import neighbourhood, rank_features, region_summary, waist_on_peak_line


class WaistScanTests(unittest.TestCase):
    def test_waist_requires_two_peaks_and_a_connected_line(self):
        field = np.zeros((10, 10))
        field[3, [1, 2, 3, 4, 5]] = [0.5, 0.4, 0.21, 0.35, 0.5]
        region = field > 0
        peaks = [(3, 1, 0.5), (3, 5, 0.5)]
        with patch("division.block6_waist_scan.significant_peaks", return_value=peaks):
            self.assertEqual(waist_on_peak_line(field, region), (3, 3))
            disconnected = region.copy()
            disconnected[3, 3] = False
            self.assertIsNone(waist_on_peak_line(field, disconnected))
        with patch("division.block6_waist_scan.significant_peaks", return_value=peaks[:1]):
            self.assertIsNone(waist_on_peak_line(field, region))

    def test_waist_wraps_across_grid_boundary(self):
        field = np.zeros((10, 10))
        field[3, [8, 9, 0, 1]] = [0.5, 0.35, 0.22, 0.5]
        with patch("division.block6_waist_scan.significant_peaks",
                   return_value=[(3, 8, 0.5), (3, 1, 0.5)]):
            self.assertEqual(waist_on_peak_line(field, field > 0), (3, 0))

    def test_neighbourhood_wraps_and_is_clipped_to_component(self):
        region = np.zeros((8, 8), dtype=bool)
        region[0, 0] = region[7, 7] = region[0, 1] = True
        mask = neighbourhood(region, (0, 0))
        self.assertEqual(int(mask.sum()), 3)
        self.assertTrue(mask[7, 7])

    def test_rate_weights_events_equally_strength_excludes_zeros(self):
        regions = [np.array([[2, 0], [0, 0]]),
                   np.array([[4, 6], [4, 0], [4, 0], [4, 0]])]
        result = region_summary(regions)
        np.testing.assert_allclose(result["rate"], [0.75, 0.125])
        np.testing.assert_allclose(result["median"], [4, 6])
        np.testing.assert_array_equal(result["active_cells"], [5, 1])
        np.testing.assert_array_equal(result["active_events"], [2, 1])

    def test_absent_strength_is_undefined(self):
        result = region_summary([np.zeros((2, 1))])
        self.assertEqual(result["rate"][0], 0)
        self.assertTrue(np.isnan(result["median"][0]))

    def test_feature_ranking_keeps_discovery_and_evaluation_separate(self):
        rows = [{"seed": seed, "feature": feature, "comparison": "test", "difference": value}
                for seed, feature, value in [(9, 0, 0.8), (9, 1, 0.1),
                                              (39, 0, -0.5), (39, 1, 0.9)]]
        result = rank_features(rows, [9], [39], "test", 2)
        self.assertEqual([x["discovery_difference"] for x in result], [0.8, 0.1])
        self.assertEqual([x["evaluation_difference"] for x in result], [-0.5, 0.9])


if __name__ == "__main__":
    unittest.main()
