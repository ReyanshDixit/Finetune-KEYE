import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from scripts import optimize_swarm as swarm


class SwarmTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "status.json"
        swarm.save(self.path, swarm.initial())

    def agent(self, role="inference"):
        return next(a for a in swarm.load(self.path)["agents"] if a["agent_id"] == role)

    def test_status_fields_and_no_freeform_blocker(self):
        with self.assertRaises(ValueError):
            swarm.update(self.path, "inference", 1, "blocked", 5, ["private text"], now=10)
        self.assertEqual(self.agent()["state"], "pending")

    def test_blocked_duration_not_reset_by_heartbeat(self):
        swarm.update(self.path, "inference", 1, "blocked", 5, ["artifact_missing"], now=10)
        swarm.update(self.path, "inference", 1, "blocked", 6, ["artifact_missing"], now=30)
        self.assertEqual(swarm.inspect_blockers(self.path, now=609), [])
        requests = swarm.inspect_blockers(self.path, now=610)
        self.assertEqual(requests[0]["idempotency_key"], "inference:1")
        self.assertEqual(swarm.inspect_blockers(self.path, now=700), [])

    def test_replacement_lease_and_attempt_cap(self):
        with self.assertRaises(ValueError):
            swarm.replace(self.path, "inference", 1, now=0)
        for generation in (1, 2, 3):
            swarm.update(self.path, "inference", generation, "blocked", 5, ["gpu_unavailable"],
                         now=generation * 1000)
            requests = swarm.inspect_blockers(self.path, now=generation * 1000 + 600)
            if generation < 3:
                self.assertEqual(len(requests), 1)
                swarm.replace(self.path, "inference", generation, now=generation * 1000 + 600)
                with self.assertRaises(ValueError):
                    swarm.update(self.path, "inference", generation, "running", 6, [], now=4000)
            else:
                self.assertEqual(requests, [])
                with self.assertRaises(ValueError):
                    swarm.replace(self.path, "inference", 3, now=4000)

    def test_recovery_before_threshold(self):
        swarm.update(self.path, "rag", 1, "blocked", 10, ["credentials_missing"], now=0)
        swarm.update(self.path, "rag", 1, "running", 20, [], now=599)
        self.assertEqual(swarm.inspect_blockers(self.path, now=601), [])
        self.assertIsNone(self.agent("rag")["blocked_since"])

    def test_terminal_and_regression_rejected(self):
        swarm.update(self.path, "workflow", 1, "running", 40, [], now=10)
        with self.assertRaises(ValueError):
            swarm.update(self.path, "workflow", 1, "running", 30, [], now=11)
        with self.assertRaises(ValueError):
            swarm.update(self.path, "workflow", 1, "complete", 99, [], now=11)
        swarm.update(self.path, "workflow", 1, "complete", 100, [], now=12)
        with self.assertRaises(ValueError):
            swarm.update(self.path, "workflow", 1, "failed", 100, [], now=13)

    def test_atomic_independent_writers(self):
        failures = []
        def worker(role):
            try:
                swarm.update(self.path, role, 1, "running", 10, [], now=10)
            except Exception as exc:
                failures.append(exc)
        threads = [threading.Thread(target=worker, args=(role,)) for role in swarm.ROLES]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(failures, [])
        self.assertEqual([self.agent(role)["progress_percentage"] for role in swarm.ROLES], [10] * 4)

    def test_validation_rejects_untrusted_fields_and_duplicate_keys(self):
        status = swarm.initial()
        status["agents"][0]["token"] = "secret"
        with self.assertRaises(ValueError):
            swarm.validate(status)
        self.path.write_text('{"version":1,"version":1,"agents":[]}')
        with self.assertRaises(ValueError):
            swarm.load(self.path)

    def test_poll_budget_and_terminal_stop(self):
        with self.assertRaises(ValueError):
            swarm.poll(self.path, swarm.MAX_WALL_SECONDS + 1)
        for role in swarm.ROLES:
            swarm.update(self.path, role, 1, "complete", 100, [], now=10)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), mock.patch.object(swarm.time, "sleep") as sleep:
            swarm.poll(self.path, 5)
        sleep.assert_not_called()
        self.assertTrue(all(a["state"] == "complete" for a in json.loads(output.getvalue())["status"]["agents"]))

    def test_poll_uses_bounded_intervals(self):
        clock = [0]
        def advance(seconds):
            clock[0] += seconds
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
            swarm.time, "monotonic", side_effect=lambda: clock[0]
        ), mock.patch.object(swarm.time, "sleep", side_effect=advance) as sleep:
            swarm.poll(self.path, 120)
        self.assertEqual([call.args for call in sleep.call_args_list], [(60,), (60,)])


if __name__ == "__main__":
    unittest.main()
