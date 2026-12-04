import unittest

import numpy as np

from division.block6_dumbbell_study import HORIZON, match_events, measure_state, outcome


def transition(mapping):
    incoming = {}
    for parent, children in mapping.items():
        for child in children:
            incoming.setdefault(child, []).append(parent)
    return mapping, incoming


def event(state, label, row, col):
    return {"state": state, "parent": {"label": label, "row": row, "col": col,
                                       "area": 20, "elongation": 1.2, "peak": 0.3},
            "peak_separation": 6.0}


class DumbbellStudyTests(unittest.TestCase):
    def test_persistent_requires_two_peaks_at_every_followup(self):
        transitions = [transition({1: [1]}) for _ in range(HORIZON)]
        self.assertEqual(outcome(1, 0, transitions, lambda *_: 2), "persistent")
        self.assertEqual(outcome(1, 0, transitions, lambda t, _: 1 if t == 4 else 2), "changed")

    def test_split_requires_two_exclusive_persistent_children(self):
        stable = transition({2: [2], 3: [3]})
        split = [transition({1: [2, 3]})] + [stable] * (HORIZON - 1)
        self.assertEqual(outcome(1, 0, split, lambda *_: 2), "split")
        split[1] = transition({2: [2], 3: []})
        self.assertEqual(outcome(1, 0, split, lambda *_: 2), "ambiguous_split")
        late = [transition({1: [1]})] * 5 + [transition({1: [2, 3]}), stable]
        self.assertEqual(outcome(1, 0, late, lambda *_: 2), "ambiguous_split")

    def test_matching_prefers_same_state_without_reusing_or_matching_nearby(self):
        splits = [event(50, 1, 0, 0), event(50, 2, 0, 30)]
        controls = [event(50, 4, 0, 12), event(40, 5, 0, 20)]
        matches = match_events(splits, controls, (64, 64))
        self.assertEqual([x["persistent"]["parent"]["label"] for x in matches], [4, 5])
        controls[0]["peak_separation"] = 20.0
        nearby = event(55, 3, 0, 2)
        self.assertEqual(len(match_events([splits[0]], [nearby, controls[0]], (64, 64))), 0)

    def test_feature_screen_counts_other_waists_and_excludes_persistent_waist_from_grid(self):
        encoded = np.array([[[1, 0], [1, 1]], [[0, 1], [0, 0]]], dtype=float)
        persistent = np.array([[True, False], [False, False]])
        split = np.array([[False, True], [False, False]])
        seen, cells, events, grid, size = measure_state(
            encoded, [("persistent", persistent), ("split", split)])
        np.testing.assert_array_equal(seen["persistent"], [1, 0])
        np.testing.assert_array_equal(seen["split"], [1, 1])
        np.testing.assert_array_equal(cells["split"], [1, 1])
        np.testing.assert_array_equal(grid, [1, 2])
        self.assertEqual(size, 3)
        self.assertEqual((events["persistent"], events["split"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
