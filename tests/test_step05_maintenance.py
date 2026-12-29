import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


readme = module(ROOT / "scripts/update_readme.py")
portfolio = module(ROOT / "scripts/portfolio_rename.py")


class MaintenanceTests(unittest.TestCase):
    def test_marker_scope_and_idempotence(self):
        before = "prefix\n" + readme.START + "\nold\n" + readme.END + "\nsuffix"
        after = readme.replace(before, "exact new status")
        self.assertTrue(after.startswith("prefix\n" + readme.START))
        self.assertTrue(after.endswith(readme.END + "\nsuffix"))
        self.assertEqual(after, readme.replace(after, "exact new status"))

    def test_local_expansion_does_not_change_rc_status(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); dataset=root/"datasets/keye-conversations-v3"; dataset.mkdir(parents=True)
            splits={"train":{"records":10},"validation":{"records":2},"holdout":{"records":1}}
            (dataset/"manifest.json").write_text(json.dumps({"private":splits,"public":splits}))
            reports=root/"reports/eval"; reports.mkdir(parents=True)
            (root/"reports/rc-eval-status.json").write_text(json.dumps({"live_model_scoring":False,"live_judge":False,"adapter_trained":False,"promotion_authorized":False}))
            (reports/"step-05-reviewed-materialization.json").write_text(json.dumps({"manifest":{"admitted_train_records":2070}}))
            status=readme.render(root)
            self.assertIn("2,070 individually editorial-reviewed",status)
            self.assertIn("not integrated into or trained on",status)
            self.assertIn("promotion authorized = false",status)

    def test_markers_required(self):
        for bad in ("no markers", readme.END + readme.START, readme.START * 2 + readme.END):
            with self.assertRaises(ValueError):
                readme.replace(bad, "new")

    def test_dry_run_matches_case_and_never_writes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); p=root/"src/data/projectCaseStudies.ts";p.parent.mkdir(parents=True)
            old='name: "Assistant Fine-Tune", path: "/case-studies/assistant-finetune", repo: "https://github.com/ReyanshDixit/assistant-finetune"'
            p.write_text(old)
            art=root/"public/media/case-studies/assistant-finetune-architecture.svg";art.parent.mkdir(parents=True);art.write_text("<svg/>")
            result=portfolio.inspect(root,False)
            self.assertEqual(result["edits"],["src/data/projectCaseStudies.ts"])
            self.assertEqual(len(result["moves"]),1)
            self.assertEqual(p.read_text(),old)
            self.assertTrue(art.exists())
            self.assertEqual(portfolio.replace_text(portfolio.replace_text(old)),portfolio.replace_text(old))
            self.assertEqual(len(result["redirect_plan"]),3)
            with self.assertRaises(ValueError):portfolio.inspect(root,True)

    def test_collision_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); p=root/"public/media/case-studies";p.mkdir(parents=True)
            (p/"assistant-finetune-architecture.svg").touch()
            (p/"finetune-keye-architecture.svg").touch()
            with self.assertRaises(ValueError):portfolio.inspect(root,False)


if __name__ == "__main__":
    unittest.main()
