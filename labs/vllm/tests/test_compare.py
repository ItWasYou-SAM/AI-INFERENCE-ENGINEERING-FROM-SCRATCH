import copy
import unittest

from helpers import lab

T = {"error": None, "steps": [{"call": str(i), "say": "", "state": {"refs": {"1": 1}, "free": [2, 3, 4]}} for i in range(8)]}


def changed(**at):
    t = copy.deepcopy(T)
    for step, (key, value) in at.items():
        t["steps"][int(step[1:])][key] = value
    return t


class DifferenceTest(unittest.TestCase):
    def test_same_traces_have_no_difference(self):
        self.assertIsNone(lab.first_difference(T, copy.deepcopy(T)))

    def test_finds_first_changed_count(self):
        mine = changed(s3=("state", {"refs": {"1": 2}, "free": [2, 3, 4]}), s5=("state", {}))
        self.assertEqual(lab.first_difference(T, mine), 3)

    def test_free_order_matters(self):
        self.assertEqual(lab.first_difference(T, changed(s6=("state", {"refs": {"1": 1}, "free": [2, 4, 3]}))), 6)

    def test_crash_counts_as_the_next_step(self):
        mine = {"error": "IndexError: no", "steps": copy.deepcopy(T["steps"][:4])}
        self.assertEqual(lab.first_difference(T, mine), 4)

    def test_other_text_is_ignored(self):
        self.assertIsNone(lab.first_difference(T, changed(s1=("call", "different words"))))


if __name__ == "__main__":
    unittest.main()
