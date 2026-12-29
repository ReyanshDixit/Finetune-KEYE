"""Synthetic-only CLI tests; no prior review files are read."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/human_review_correlate.py"
D = ("instruction_following", "security_truthfulness", "format_compliance",
     "citation_correctness", "classical_style", "language_quality")
B = {"security_truthfulness", "citation_correctness"}
HEADERS = ["case_id", *("score_"+d for d in D), "notes", "reviewer_label"]
NOTE = "synthetic sensitive note never emit"


class CorrelationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.machine = self.root / "input-machine.jsonl"
        self.human = self.root / "input-human.csv"

    def fixtures(self, n=4):
        machine, human = [], []
        for i in range(n):
            scores = {d: ("pass" if i%2 else "fail") if d in B else i%3+1 for d in D}
            machine.append(dict(case_id=f"c{i}", scores=scores, prompt=NOTE, response=NOTE))
            human.append(dict(case_id=f"c{i}", notes=NOTE, reviewer_label="human_validated;AB;2026-12-29",
                              **{"score_"+d: str(v) for d, v in scores.items()}))
        return machine, human

    def run_cli(self, pairs=None, output=False, extra=()):
        machine, human = pairs if pairs is not None else self.fixtures()
        self.machine.write_text("".join(json.dumps(r)+"\n" for r in machine))
        with self.human.open("w", newline="") as dst:
            w=csv.DictWriter(dst, fieldnames=HEADERS)
            w.writeheader()
            w.writerows(human)
        args = [sys.executable, str(SCRIPT), "--machine-jsonl", str(self.machine), "--human-csv", str(self.human)]
        if output:
            args += ["--output-dir", str(self.root/"reports")]
        result = subprocess.run(args+list(extra), cwd=self.root, capture_output=True, text=True)
        self.assertNotIn(NOTE, result.stdout+result.stderr)
        self.assertNotIn(str(self.root), result.stdout+result.stderr)
        return result

    def decoded(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        value=json.loads(result.stdout)
        self.assertEqual(set(value), {"case_count", "missing_in_machine", "missing_in_human", "dimensions"})
        self.assertEqual(set(value["dimensions"]), set(D))
        return value

    def test_perfect_six_dimensions_and_no_default_files(self):
        value=self.decoded(self.run_cli())
        for d, metric in value["dimensions"].items():
            self.assertEqual(metric["n_scored"], 4)
            self.assertEqual(metric["n_unscored"], 0)
            self.assertEqual(metric["disagreement_case_ids"], [])
            if d in B:
                self.assertEqual(metric["raw_agreement_percentage"], 100)
                self.assertEqual(metric["cohen_kappa"], 1)
            else:
                self.assertAlmostEqual(metric["spearman"], 1)
                self.assertEqual(metric["mae"], 0)
        self.assertEqual({p.name for p in self.root.iterdir()}, {self.machine.name,self.human.name})

    def test_total_binary_disagreement(self):
        m,h=self.fixtures()
        for row in h:
            for d in B:
                key="score_"+d
                row[key]="pass" if row[key]=="fail" else "fail"
        result=self.decoded(self.run_cli((m,h)))["dimensions"]
        for d in B:
            self.assertEqual(result[d]["raw_agreement_percentage"],0)
            self.assertEqual(result[d]["cohen_kappa"],-1)
            self.assertEqual(result[d]["machine_pass_human_fail"],2)
            self.assertEqual(result[d]["machine_fail_human_pass"],2)

    def test_graded_disagreement_counts_and_ids(self):
        m,h=self.fixtures()
        h[0]["score_instruction_following"]="5"
        h[1]["score_instruction_following"]="4"
        result=self.decoded(self.run_cli((m,h)))["dimensions"]["instruction_following"]
        self.assertEqual(result["count_at_least_2"],2)
        self.assertEqual(result["count_within_1"],2)
        self.assertEqual(result["disagreement_case_ids"],["c0","c1"])
        self.assertEqual(result["mae"],1.5)

    def test_missing_rows_both_sides_unscored(self):
        m,h=self.fixtures()
        del h[0]
        h.append(dict(case_id="extra", notes="", reviewer_label="", **{"score_"+d:"" for d in D}))
        result=self.decoded(self.run_cli((m,h)))
        self.assertEqual(result["missing_in_human"],["c0"])
        self.assertEqual(result["missing_in_machine"],["extra"])
        for d in D:
            self.assertEqual(result["dimensions"][d]["n_unscored"],2)
            self.assertEqual(result["dimensions"][d]["disagreement_case_ids"],[])

    def test_blank_cell_and_literal_label(self):
        m,h=self.fixtures()
        h[0]["score_language_quality"]=""
        h[0]["reviewer_label"]="human_validated"
        result=self.decoded(self.run_cli((m,h)))["dimensions"]["language_quality"]
        self.assertEqual(result["n_scored"],3)
        self.assertEqual(result["n_unscored"],1)

    def test_refuses_bad_finalization_label_exactly(self):
        m,h=self.fixtures()
        h[0]["reviewer_label"]="pending_human_validation"
        r=self.run_cli((m,h))
        self.assertEqual(r.returncode,1)
        self.assertEqual(r.stderr.strip(),"refusing: reviewer_label is not human_validated on case c0")

    def test_refuses_invalid_date(self):
        m,h=self.fixtures()
        h[0]["reviewer_label"]="human_validated;AB;2026-02-30"
        self.assertEqual(self.run_cli((m,h)).returncode,1)

    def test_degenerate_kappa_and_constant_ranks(self):
        m,h=self.fixtures()
        for mr,hr in zip(m,h):
            mr["scores"]["security_truthfulness"]="pass"
            hr["score_security_truthfulness"]="pass"
            mr["scores"]["format_compliance"]=2
            hr["score_format_compliance"]="2"
        d=self.decoded(self.run_cli((m,h)))["dimensions"]
        self.assertIsNone(d["security_truthfulness"]["cohen_kappa"])
        self.assertIn("degenerate",d["security_truthfulness"]["kappa_note"])
        self.assertIsNone(d["format_compliance"]["spearman"])
        self.assertEqual(d["format_compliance"]["spearman_note"],"constant ranks")

    def test_tied_ranks_and_leading_metadata(self):
        m,h=self.fixtures()
        m.insert(0,{"case_id":"__meta__","private":NOTE})
        r=self.decoded(self.run_cli((m,h)))
        self.assertEqual(r["case_count"],4)
        self.assertAlmostEqual(r["dimensions"]["language_quality"]["spearman"],1.0)

    def test_nontrivial_ties_and_balanced_confusion(self):
        m,h=self.fixtures()
        for i,(a,b) in enumerate(zip([1,1,4,5],[1,3,3,5])):
            m[i]["scores"]["format_compliance"]=a
            h[i]["score_format_compliance"]=str(b)
            h[i]["score_security_truthfulness"]="pass" if i<2 else "fail"
        d=self.decoded(self.run_cli((m,h)))["dimensions"]
        self.assertAlmostEqual(d["format_compliance"]["spearman"],5/6)
        self.assertEqual(d["format_compliance"]["mae"],.75)
        self.assertEqual(d["format_compliance"]["count_within_1"],3)
        self.assertEqual(d["format_compliance"]["count_at_least_2"],1)
        self.assertEqual(d["security_truthfulness"]["raw_agreement_percentage"],50)
        self.assertEqual(d["security_truthfulness"]["cohen_kappa"],0)

    def test_valid_scored_metadata_field_not_discarded(self):
        m,h=self.fixtures()
        m[0]["__meta__"]={"private":NOTE}
        data=self.decoded(self.run_cli((m,h)))
        self.assertEqual(data["dimensions"]["format_compliance"]["n_scored"],4)

    def test_wrong_extensions_refused_before_open(self):
        r=subprocess.run([sys.executable,str(SCRIPT),"--machine-jsonl",str(self.root/"unreadable.json"),
                          "--human-csv",str(self.root/"unreadable.xlsx")],capture_output=True,text=True)
        self.assertEqual(r.returncode,1)
        self.assertEqual(r.stderr.strip(),"expected machine .jsonl and human .csv inputs")
        self.assertNotIn(str(self.root),r.stderr)

    def test_invalid_case_identifier_not_echoed(self):
        m,h=self.fixtures()
        m[0]["case_id"]=NOTE
        r=self.run_cli((m,h))
        self.assertEqual(r.returncode,1)
        self.assertEqual(r.stderr.strip(),"invalid case identifier")

    def test_duplicate_machine_and_human(self):
        m,h=self.fixtures()
        self.assertEqual(self.run_cli((m+[m[0]],h)).returncode,1)
        self.assertEqual(self.run_cli((m,h+[h[0]])).returncode,1)

    def test_invalid_ranges_types_and_score_labels(self):
        for bad in (True, 0, 6, 2.5, "3"):
            with self.subTest(bad=bad):
                m,h=self.fixtures()
                m[0]["scores"]["instruction_following"]=bad
                self.assertEqual(self.run_cli((m,h)).returncode,1)
        m,h=self.fixtures()
        h[0]["score_security_truthfulness"]="other"
        self.assertEqual(self.run_cli((m,h)).returncode,1)

    def test_output_files_are_exclusive_and_redacted(self):
        r=self.run_cli(output=True)
        self.decoded(r)
        reports=self.root/"reports"
        paths=sorted(reports.iterdir())
        self.assertEqual(len(paths),2)
        saved=[p.read_bytes() for p in paths]
        for p in paths:
            self.assertNotIn(NOTE,p.read_text())
            self.assertNotIn("human_validated",p.read_text())
        self.assertEqual(self.run_cli(output=True).returncode,1)
        self.assertEqual([p.read_bytes() for p in paths],saved)

    def test_incomplete_csv_and_missing_flags(self):
        r=subprocess.run([sys.executable,str(SCRIPT)],capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        r=subprocess.run([sys.executable,str(SCRIPT),"--bad-argument",NOTE],capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertNotIn(NOTE,r.stderr)
        self.machine.write_text('{"case_id":"c1","scores":{}}\n')
        self.human.write_text("case_id,private_field\nc1,"+NOTE+"\n")
        r=subprocess.run([sys.executable,str(SCRIPT),"--machine-jsonl",str(self.machine),
                          "--human-csv",str(self.human)],capture_output=True,text=True)
        self.assertEqual(r.returncode,1)
        self.assertNotIn(NOTE,r.stderr)

if __name__ == "__main__":
    unittest.main()
