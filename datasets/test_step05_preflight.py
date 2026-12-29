import unittest
from pathlib import Path

import step05_preflight as gate


class Step05PreflightTests(unittest.TestCase):
    def test_frozen_pilot_and_no_admission_without_private_bytes(self):
        report = gate.run()
        self.assertEqual(report["holdout_records"],20)
        self.assertEqual(report["holdout_exact_public_leaks"],0)
        self.assertEqual(report["admitted_train_records"],0)
        self.assertEqual(report["candidate_records"],32)
        self.assertEqual(report["provisional_unique_candidates"] + sum(report["rejected"].values()),32)
        self.assertFalse(report["private_leakage_verified"])

    def test_private_incomplete_fails(self):
        with self.assertRaises(ValueError):
            gate.private_rows(gate.HERE)

    def test_code_reasoning_fixture_results(self):
        self.assertEqual(sum(x*x for x in (2,5,7)),78)
        data=[4,8,15];data.pop(0);data.append(16)
        self.assertEqual(data,[8,15,16])
        self.assertEqual({n:n+2 for n in [1,3,5]}[3],5)
        self.assertEqual(9/120*100,7.5)


if __name__ == "__main__":
    unittest.main()
