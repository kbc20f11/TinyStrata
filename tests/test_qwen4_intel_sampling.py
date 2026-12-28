"""Exercise the Intel Qwen4 CLI and request sampling assignments without a GPU or model."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CMAKE = os.environ.get("CMAKE_COMMAND") or shutil.which("cmake")

PROBE = r"""
#include <cmath>
#include <limits>

bool check(float input, float expected) {
    struct Params { float temperature; bool greedy; };
    Params o{input, false}, sp{-1, false}, req_sp{-1, false};
    float req_temperature = input;
    #include "sampling.inc"
    return sp.temperature == expected && req_sp.temperature == expected
        && req_sp.greedy == (expected == 0.0f);
}

int main() {
    volatile float nan = std::numeric_limits<float>::quiet_NaN();
    const float floor = 1e-4f;
    const float above = std::nextafter(floor, 1.0f);
    return !(check(0.0f, 0.0f) && check(nan, 0.0f) &&
             check(std::numeric_limits<float>::denorm_min(), 0.0f) &&
             check(1e-5f, 0.0f) && check(std::nextafter(floor, 0.0f), 0.0f) &&
             check(floor, floor) && check(above, above) && check(0.7f, 0.7f) && check(1.0f, 1.0f));
}
"""

PROJECT = """
cmake_minimum_required(VERSION 3.22)
project(qwen4_sampling NONE)
include(CheckLanguage)
check_language(CXX)
if(CMAKE_CXX_COMPILER)
  enable_language(CXX)
  add_executable(probe probe.cpp)
  target_compile_features(probe PRIVATE cxx_std_17)
  file(GENERATE OUTPUT "probe-$<CONFIG>.txt" CONTENT "$<TARGET_FILE:probe>")
endif()
"""


@unittest.skipUnless(CMAKE, "CMake is required for the CPU sampling check")
class IntelQwen4Sampling(unittest.TestCase):
    def test_temperature_before_verification_and_drafting(self):
        patch = (ROOT / "cmake/qwen4_intel_upstream.patch").read_text(encoding="utf-8")
        section = patch.split("+++ b/engine/sycl/src/program/generate.cpp\n", 1)[1].split("\ndiff --git ", 1)[0]
        # Compile both assignments with the helper from the actual patch.
        lines = [line[1:] for line in section.splitlines() if line.startswith("+")
                 and line[1:].lstrip().startswith(("constexpr auto sampling_temperature", "sp.temperature =",
                                                    "req_sp.temperature =", "req_sp.greedy ="))]
        self.assertEqual(len(lines), 4)
        with tempfile.TemporaryDirectory(prefix="qwen4-sampling-") as tmp:
            directory = Path(tmp)
            (directory / "sampling.inc").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (directory / "probe.cpp").write_text(PROBE, encoding="utf-8")
            (directory / "CMakeLists.txt").write_text(PROJECT, encoding="utf-8")

            def run(*command):
                result = subprocess.run(command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        encoding="utf-8", errors="replace", timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout)

            run(CMAKE, "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release")
            path = directory / "build/probe-Release.txt"
            if not path.exists():
                self.skipTest("No host C++ compiler")
            run(CMAKE, "--build", "build", "--config", "Release")
            run(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
