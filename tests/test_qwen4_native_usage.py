"""Set QWEN4_TEST_EXE to the staged CUDA or HIP engine with its runtime on PATH."""
import os
from pathlib import Path
import subprocess
import unittest


@unittest.skipUnless(os.environ.get("QWEN4_TEST_EXE"), "Set QWEN4_TEST_EXE to test the native Qwen4 CLI")
class NativeQwen4UsageTest(unittest.TestCase):
    def test_usage_is_complete_on_help_and_invalid_arguments(self):
        exe = Path(os.environ["QWEN4_TEST_EXE"]).resolve(strict=True)
        # All three paths print usage before device selection, even on a CPU-only builder.
        for arg, status in [("--help", 0), ("-h", 0), ("--bad-argument", 2)]:
            with self.subTest(arg=arg):
                result = subprocess.run([str(exe), arg], stdin=subprocess.DEVNULL,
                                        capture_output=True, timeout=15)
                self.assertEqual(result.returncode, status, result.stderr[-500:])
                self.assertIn(b"Decode about 3% slower", result.stderr)
                self.assertIn(b"--gpu-stages", result.stderr)


if __name__ == "__main__":
    unittest.main()
