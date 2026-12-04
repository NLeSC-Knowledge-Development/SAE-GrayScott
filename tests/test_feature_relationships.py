import unittest

import numpy as np

from features.feature_relationships import bin_statistics, example_index


class FeatureRelationshipTests(unittest.TestCase):
    def test_bins_exclude_nonfinite_and_summarise_only_active_values(self):
        rows, r = bin_statistics([0, 1, 2, 3, np.nan], [0, 0, 1, 3, 9], bins=2)
        self.assertEqual([row["count"] for row in rows], [2, 2])
        self.assertEqual([row["active_count"] for row in rows], [0, 2])
        self.assertEqual([row["rate"] for row in rows], [0, 1])
        self.assertTrue(np.isnan(rows[0]["median_on"]))
        self.assertEqual((rows[1]["median_on"], rows[1]["q25_on"], rows[1]["q75_on"]),
                         (2, 1.5, 2.5))
        self.assertAlmostEqual(r, np.corrcoef([0, 1, 2, 3], [0, 0, 1, 3])[0, 1])

    def test_constant_target_and_mismatched_lengths_fail(self):
        with self.assertRaisesRegex(ValueError, "constant"):
            bin_statistics([1, 1, 1], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "one feature activation"):
            bin_statistics([1, 2], [1])

    def test_94_selects_state_with_most_active_cells(self):
        z = np.array([[[0, 0], [0, 0]], [[0, 1], [0, 0]], [[1, 1], [0, 0]]])
        self.assertEqual(example_index(94, z), 2)
        self.assertEqual(example_index(117, z), 0)
        with self.assertRaisesRegex(ValueError, "off in every"):
            example_index(94, np.zeros_like(z))


if __name__ == "__main__":
    unittest.main()
