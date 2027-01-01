import copy
import unittest
from scripts.check_live_benchmark import check, NATIVE_PROFILES, PLE_SHA


def report(mode, tuning):
    return {"mode": mode, "tuning": tuning, "status": "complete", "native_revision": "9bee005",
            "native_binary_sha256": "a" * 64, "ple_sha256": PLE_SHA,
            "evidence": "native_runtime_diagnostic_not_release_qualification",
            "repo_dirty": False, "repo_revision": "d" * 40, "hardware": {"system": "Darwin"}, "workload": {"repeats": 5},
            "profiles": {name: {"status": "complete", "model_sha256": NATIVE_PROFILES[name].digest}
                         for name in ("full-q4", "full-q5")}}


class LiveBenchmarkGateTests(unittest.TestCase):
    def test_live_pair_shape(self):
        self.assertTrue(check(report("live", "baseline"), report("live", "compact")))

    def test_wrong_matching_model_digest_cannot_promote(self):
        old, new = report("live", "baseline"), report("live", "compact")
        for item in (old, new):
            item["profiles"]["full-q4"]["model_sha256"] = "d" * 64
        with self.assertRaises(ValueError):
            check(old, new)

    def test_fixture_cannot_promote(self):
        with self.assertRaises(ValueError):
            check(report("fixture", "baseline"), report("fixture", "compact"))

    def test_missing_profile_repeat_or_wrong_binary(self):
        for change in ({"profiles": {"full-q4": {"status": "complete"}}},
                       {"workload": {"repeats": 4}}, {"native_revision": "other"},
                       {"native_binary_sha256": None}, {"hardware": {"kind": "different"}},
                       {"ple_sha256": "c" * 64}, {"evidence": "fixture_only_no_inference"},
                       {"repo_revision": "garbage"}):
            changed = copy.deepcopy(report("live", "compact"))
            changed.update(change)
            with self.assertRaises(ValueError):
                check(report("live", "baseline"), changed)


if __name__ == "__main__":
    unittest.main()
