"""Exercise the new-model CI step against a real Git base and proposed commit."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(__file__).resolve().parents[1] / "scripts/check-model-addition.py"
REPORT = "benchmark/results/new-model.md"


def kv_comparison():
    return {
        "report": REPORT,
        "hardware": "RTX PRO 4000 Blackwell SFF 24 GB",
        "fp8": {"generation_tok_s": 95, "prefill_4k_tok_s": 1200, "prefill_16k_tok_s": 900, "quality": "pass"},
        "int8": {"generation_tok_s": 90, "prefill_4k_tok_s": 1120, "prefill_16k_tok_s": 825, "quality": "pass"},
        "selected_default": "fp8",
    }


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
        self.write(REPORT, "Model and hardware measurements.\n")
        self.write("benchmark/model-additions/new-model.json", json.dumps({
            "native_gpu": REPORT, "output_quality": REPORT, "benchmark": REPORT, **kv,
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

        self.add_evidence(kv_comparison={**kv_comparison(), "report": "benchmark/results/missing.md"})
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("kv_comparison.report points to a missing", result.stderr)

        self.add_evidence()
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FP8/INT8 comparison", result.stderr)

        self.add_evidence(kv_comparison=kv_comparison())
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_report_only_and_int8_only_comparisons_fail(self):
        self.add_model()
        self.add_evidence(kv_comparison=REPORT)
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("must contain measured FP8 and INT8 results", result.stderr)

        int8_only = kv_comparison()
        int8_only.pop("fp8")
        int8_only["selected_default"] = "int8"
        self.add_evidence(kv_comparison=int8_only)
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("kv_comparison.fp8 must contain measured throughput", result.stderr)

    def test_kv_comparison_checks_throughput_and_quality(self):
        self.add_model()
        comparison = kv_comparison()
        for value in (True, 0, -1, float("nan"), float("inf")):
            with self.subTest(throughput=value):
                comparison["fp8"]["prefill_16k_tok_s"] = value
                self.add_evidence(kv_comparison=comparison)
                result = self.check()
                self.assertEqual(result.returncode, 1)
                self.assertIn("prefill_16k_tok_s must be a finite positive number", result.stderr)

        comparison = kv_comparison()
        comparison["fp8"]["quality"] = "regression"
        self.add_evidence(kv_comparison=comparison)
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("selected_default must pass the quality checks", result.stderr)

        comparison["selected_default"] = "int8"
        self.add_evidence(kv_comparison=comparison)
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
        self.add_evidence(kv_comparison=kv_comparison())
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
