from collections import Counter
import unittest

from rlvr.learning.tasks import instances, validate_spec
from rlvr.repair.benchmark import source, policy


class LearningTasksTests(unittest.TestCase):
    def test_disjoint_structurally_balanced_programs(self):
        seen = set()
        for split, count in [("train", 8), ("development", 8), ("test", 16)]:
            specs = instances(split)
            self.assertEqual(len(specs), count)
            contexts = Counter((s["guard"], s["column_order"], s["row_order"]) for s in specs)
            self.assertEqual(len(contexts), 8)
            self.assertEqual(set(contexts.values()), {count // 8})
            for s in specs:
                validate_spec(s)
                key = (s["guard"], s["column_order"], s["row_order"], tuple(s["faults"]))
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertEqual(policy(source(s), s), (True, None))
                self.assertEqual(policy(source(s, True), s), (True, None))
                self.assertNotEqual(source(s), source(s, True))

    def test_fault_tampering_rejected(self):
        s = instances("train")[0]
        s["faults"] = []
        with self.assertRaises(ValueError):
            validate_spec(s)


if __name__ == "__main__":
    unittest.main()
