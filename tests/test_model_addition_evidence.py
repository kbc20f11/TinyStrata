"""Exercise the new-model CI step against a real Git base and proposed commit."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(__file__).resolve().parents[1] / "scripts/check-model-addition.py"


class ModelAdditionEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="tinystrata-review-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.git("init", "-q")
        self.git("config", "user.name", "TinyStrata Test")
        self.git("config", "user.email", "test@example.invalid")
        self.write("serve/model_profiles.py", "_MODELS = {'existing': 'test'}\n")
        self.commit()
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def commit(self):
        self.git("add", ".")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "Fixture update")

    def check(self, *, root=None, base=None):
        return subprocess.run([sys.executable, str(CHECK), base or self.base], cwd=root or self.root,
                              capture_output=True, text=True)

    def add_model(self):
        self.write("serve/model_ids.py", "MODEL = 'new-model'\n")
        self.write("serve/model_profiles.py", "from serve.model_ids import MODEL\n"
                   "_MODELS = {'existing': 'test', MODEL: 'test'}\n")
        self.commit()

    def add_evidence(self, **kv):
        report = "benchmark/results/new-model.md"
        self.write(report, "Model and hardware measurements.\n")
        self.write("benchmark/model-additions/new-model.json", json.dumps({
            "native_gpu": report, "output_quality": report, "benchmark": report, **kv,
        }))
        self.commit()

    def test_existing_models_do_not_require_evidence(self):
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_base_cannot_skip_the_check(self):
        result = self.check(base="0" * 40)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Could not compare the managed model catalogs", result.stderr)

    def test_new_model_requires_evidence_and_comparison(self):
        self.add_model()
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("benchmark/model-additions/new-model.json", result.stderr)

        self.add_evidence(kv_comparison="benchmark/results/missing.md")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("kv_comparison points to a missing", result.stderr)

        self.add_evidence()
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FP8/INT8 comparison", result.stderr)

        self.add_evidence(kv_comparison="benchmark/results/new-model.md")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_deferral_needs_a_direct_review_link(self):
        self.add_model()
        self.add_evidence(kv_deferral="https://github.com/kbc20f11/TinyStrata/issues/30")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("must link directly", result.stderr)

        self.add_evidence(kv_deferral="https://github.com/kbc20f11/TinyStrata/issues/30#issuecomment-123")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_shallow_pr_merge_checkout_has_the_base_catalog(self):
        self.git("switch", "-qc", "proposed")
        self.add_model()
        self.add_evidence(kv_comparison="benchmark/results/new-model.md")
        self.git("switch", "-qc", "pr-merge", self.base)
        self.write("base-change.txt", "The base branch moved independently.\n")
        self.commit()
        updated_base = self.git("rev-parse", "HEAD").strip()
        self.git("-c", "commit.gpgsign=false", "merge", "-q", "--no-edit", "--no-ff", "proposed")
        clone = self.root / "shallow"
        self.git("clone", "-q", "--depth=2", self.root.as_uri(), str(clone))

        result = self.check(root=clone, base=updated_base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("evidence checked for new-model", result.stdout)


if __name__ == "__main__":
    unittest.main()
