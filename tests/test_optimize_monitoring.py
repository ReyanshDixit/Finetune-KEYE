import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from monitoring import daemon
from scripts import optimize_swarm_v2 as swarm

class MonitoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_fail_closed_without_evidence(self):
        with patch.object(daemon,"github",return_value=("pass","a"*40,204)):
            result=daemon.once(self.root,1000)
        self.assertFalse(result["go"])
        self.assertEqual(result["checks"]["rag"],"unknown")
        self.assertEqual(json.loads((self.root/"status_latest.json").read_text()),result)

    def test_stale_mismatch_evidence(self):
        p=self.root/"rag-evidence.json"
        p.write_text(json.dumps({"head_sha":"b"*40,"observed_at":100,"status":"pass"}))
        p.chmod(0o600)
        self.assertEqual(daemon.evidence(p,"a"*40,1000),"unknown")
        self.assertEqual(daemon.evidence(p,"b"*40,100000),"unknown")
        self.assertEqual(daemon.evidence(p,"b"*40,1000),"pass")

    def test_issue_never_for_unknown(self):
        with patch.object(daemon,"_cmd") as cmd:
            self.assertFalse(daemon.issue({"checks":{"ci":"unknown"},"head_sha":"a"*40},self.root))
            cmd.assert_not_called()

    def test_required_ci_excludes_only_optional_skipped_release_job(self):
        pr={"number":204,"headRefName":"optimize-v2","baseRefName":"main","state":"OPEN","headRefOid":"a"*40,
            "statusCheckRollup":[{"name":n,"conclusion":"SUCCESS"} for n in ("validate","validate","smoke","GitGuardian Security Checks")]+[{"name":"rc-full-eval","conclusion":"SKIPPED"}]}
        with patch.object(daemon,"_cmd",return_value=json.dumps(pr)):
            self.assertEqual(daemon.github(204),("pass","a"*40,204))
        pr["statusCheckRollup"].pop(1)
        with patch.object(daemon,"_cmd",return_value=json.dumps(pr)):
            self.assertEqual(daemon.github(204),("unknown","a"*40,204))

    def test_terminal_pr_and_forged_audit(self):
        with patch.object(daemon,"_cmd",return_value=json.dumps({"number":204,"headRefName":"optimize-v2","baseRefName":"main","state":"MERGED","headRefOid":"a"*40})):
            self.assertEqual(daemon.github(204),("terminal","a"*40,204))
            result=daemon.once(self.root,1000,pr_number=204)
        self.assertTrue(result["terminal_pr"])
        self.assertFalse(result["go"])
        bad=self.root/"security_audit.jsonl"
        bad.write_text("{}\n")
        bad.chmod(0o600)
        self.assertEqual(daemon.security(bad,1000),("unknown",None))

    def test_v2_lease_and_15_min(self):
        p=self.root/"status.json"
        swarm.save(p,swarm.initial())
        swarm.change(p,"security",1,"blocked",30,["verification_failed"],files=2,tests=5,passed=4,now=100)
        self.assertEqual(swarm.check(p,999)["requests"],[])
        self.assertEqual(len(swarm.check(p,1000)["requests"]),1)
        self.assertEqual(swarm.check(p,1001)["requests"],[])
        swarm.replace(p,"security",1,1002)
        with self.assertRaises(ValueError):
            swarm.change(p,"security",1,"running",40,files=2,tests=5,passed=4,now=1003)
        with self.assertRaises(ValueError):
            swarm.change(p,"security",2,"running",40,files=2,tests=5,passed=6,now=1003)

if __name__=="__main__":
    unittest.main()
