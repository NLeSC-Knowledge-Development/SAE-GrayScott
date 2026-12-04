import unittest

from division.block6_sequential_division import HORIZON, follow_lineage, make_triplets, stable_history


def transition(mapping):
    incoming = {}
    for parent, children in mapping.items():
        for child in children:
            incoming.setdefault(child, []).append(parent)
    return mapping, incoming


class SequentialDivisionTests(unittest.TestCase):
    def test_persistent_two_and_sequential_three(self):
        first = transition({1: [2, 3]})
        two = [first] + [transition({2: [2], 3: [3]}) for _ in range(HORIZON - 1)]
        self.assertEqual(follow_lineage(1, 0, two)[0], "two")
        sequential = [first, transition({2: [2, 4], 3: [3]})]
        sequential += [transition({2: [2], 3: [3], 4: [4]}) for _ in range(HORIZON - 2)]
        self.assertEqual(follow_lineage(1, 0, sequential)[0], "sequential_three")
        direct = [transition({1: [2, 3, 4]})]
        direct += [transition({2: [2], 3: [3], 4: [4]}) for _ in range(HORIZON - 1)]
        self.assertEqual(follow_lineage(1, 0, direct)[0], "direct_three")

    def test_rejects_late_split_merger_and_disappearance(self):
        first = transition({1: [2, 3]})
        stable = transition({2: [2], 3: [3]})
        late = [first] + [stable] * 4 + [transition({2: [2, 4], 3: [3]}),
                                         transition({2: [2], 3: [3], 4: [4]})]
        self.assertIsNone(follow_lineage(1, 0, late))
        merger = [transition({1: [2, 3], 9: [3]})] + [stable] * (HORIZON - 1)
        self.assertIsNone(follow_lineage(1, 0, merger))
        missing = [first, transition({2: [2], 3: []})] + [stable] * (HORIZON - 2)
        self.assertIsNone(follow_lineage(1, 0, missing))

    def test_history_must_be_exclusive(self):
        self.assertTrue(stable_history(3, 2, [transition({1: [2]}), transition({2: [3]})]))
        self.assertFalse(stable_history(3, 2, [transition({1: [2, 4]}), transition({2: [3]})]))

    def test_sister_and_ordinary_control_are_distinct_from_daughter(self):
        def obj(label):
            return {"label": label, "area": 20, "elongation": 1.2, "peak": 0.3}

        parent, sister, control = obj(2), obj(3), obj(10)
        event = {"state": 0, "lineage": [[1], [2, 3], [4, 5, 6]]}
        groups = {"sequential_three": [event],
                  "two": [{"state": 1, "parent": parent}, {"state": 1, "parent": control}]}
        segmented = [(None, []), (None, [parent, sister, control])]
        transitions = [transition({1: [2, 3]}), transition({2: [4, 5], 3: [6]})]
        triplets = make_triplets(groups, segmented, transitions)
        self.assertEqual(len(triplets), 1)
        self.assertEqual(triplets[0]["parent"]["label"], 2)
        self.assertEqual(triplets[0]["sister"]["label"], 3)
        self.assertEqual(triplets[0]["control"]["label"], 10)


if __name__ == "__main__":
    unittest.main()
