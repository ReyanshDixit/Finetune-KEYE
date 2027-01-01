import copy
import unittest
from scripts.check_live_benchmark import check


def report(mode, tuning):
    return {"mode": mode, "tuning": tuning, "status": "complete", "native_revision": "9bee005",
            "native_binary_sha256": "a" * 64, "ple_sha256": "b" * 64,
            "repo_dirty": False, "repo_revision": "d" * 40, "hardware": {"system": "Darwin"}, "workload": {"repeats": 5},
            "profiles": {"full-q4": {"status": "complete"}, "full-q5": {"status": "complete"}}}


class LiveBenchmarkGateTests(unittest.TestCase):
    def test_live_pair_shape(self):
        self.assertTrue(check(report("live", "baseline"), report("live", "compact")))

    def test_fixture_cannot_promote(self):
        with self.assertRaises(ValueError):
            check(report("fixture", "baseline"), report("fixture", "compact"))

    def test_missing_profile_repeat_or_wrong_binary(self):
        for change in ({"profiles": {"full-q4": {"status": "complete"}}},
                       {"workload": {"repeats": 4}}, {"native_revision": "other"},
                       {"native_binary_sha256": None}, {"hardware": {"kind": "different"}}):
            changed = copy.deepcopy(report("live", "compact"))
            changed.update(change)
            with self.assertRaises(ValueError):
                check(report("live", "baseline"), changed)


if __name__ == "__main__":
    unittest.main()
