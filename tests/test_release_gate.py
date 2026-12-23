import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from release_gate import assess

class ReleaseGateTests(unittest.TestCase):
    def test_missing_evidence_blocks(self):
        self.assertFalse(any(assess({}, {}, {}, {}).values()))
    def test_passing_transport_does_not_promote_model(self):
        r = assess({"cases":20, "heuristic_passes":{"tuned":12}},
                   {"tuned":{"runs":[{}]*5,"p95_latency_ms":4000}},
                   {"health_status":200,"invalid_key_status":401,"chat_status":200},
                   {"dependencies":[{"name":"pkg","vulns":[]}]})
        self.assertTrue(r["authenticated_api_smoke"])
        self.assertTrue(r["audited_dependencies"])
        self.assertFalse(r["general_heuristic_floor"])
        self.assertFalse(r["cpu_latency_100_samples"])
        self.assertFalse(all(r.values()))
