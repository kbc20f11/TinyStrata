"""CPU-only fault injection against the CUDA/HIP expert-copy helpers in the shipped patch.

Run with CMake and a host C++ compiler. No model, upstream checkout or GPU SDK is needed.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CMAKE = os.environ.get("CMAKE_COMMAND") or shutil.which("cmake")

PROJECT = """
cmake_minimum_required(VERSION 3.22)
project(expert_copy_probe NONE)
include(CheckLanguage)
check_language(CXX)
if(CMAKE_CXX_COMPILER)
  enable_language(CXX)
  add_executable(probe probe.cpp)
  target_compile_features(probe PRIVATE cxx_std_17)
  file(GENERATE OUTPUT "probe-$<CONFIG>.txt" CONTENT "$<TARGET_FILE:probe>")
endif()
"""

PROBE = r'''
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
enum cudaError_t { cudaSuccess, cudaErrorNotReady, record_failure, transfer_failure };
struct Stream { cudaError_t result = cudaSuccess; int waits = 0; };
struct Event { cudaError_t record = cudaSuccess, result = cudaSuccess; int queries = 0, waits = 0; };
using cudaStream_t = Stream*;
using cudaEvent_t = Event*;
static cudaError_t last = cudaSuccess;
static cudaError_t cudaGetLastError() { auto error = last; last = cudaSuccess; return error; }
static const char* cudaGetErrorString(cudaError_t e) {
    return e == record_failure ? "record" : e == transfer_failure ? "transfer" : "not ready";
}
static cudaError_t cudaEventRecord(Event* e, Stream*) { return e->record; }
static cudaError_t cudaEventQuery(Event* e) { ++e->queries; return e->result; }
static cudaError_t cudaEventSynchronize(Event* e) { ++e->waits; return e->result; }
static cudaError_t cudaStreamSynchronize(Stream* s) { ++s->waits; return s->result; }
enum CopyKind { cudaMemcpyHostToDevice };
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t size, CopyKind, Stream* s) {
    if (s->result == cudaSuccess) std::memcpy(dst, src, size);
    return s->result;
}
static cudaError_t cudaStreamWaitEvent(Stream* s, Event*, int) { return s->result; }
struct Fatal { std::string message; };
[[noreturn]] static void exit_gpu_fatal(const std::string& what) { throw Fatal{what}; }
namespace strata::core {
[[noreturn]] void exit_device_error(const char* what, const char* text) { throw Fatal{std::string(what) + ": " + text}; }
}

#include "expert_copies.inc"

template<class F> static void expect_fatal(F operation, const char* reason) {
    try { operation(); }
    catch (const Fatal& f) {
        CHECK(f.message.find(reason) != std::string::npos);
        return;
    }
    throw std::runtime_error("an unconfirmed transfer was allowed to continue");
}

int main() try {
    Stream copy;
    Event done;
    record_expert_copies(&done, &copy);
    CHECK(copy.waits == 0);
    done.result = cudaErrorNotReady;
    CHECK(!expert_copies_done(&done, false));
    CHECK(done.queries == 1 && done.waits == 0 && copy.waits == 0);
    done.result = cudaSuccess;
    CHECK(expert_copies_done(&done, false));
    CHECK(expert_copies_done(&done, true));
    CHECK(done.queries == 2 && done.waits == 1);

    // A reused event still reports success from the previous batch when the
    // new record fails. The actual copy stream must finish before returning.
    done.record = record_failure;
    record_expert_copies(&done, &copy);
    CHECK(copy.waits == 1);
    last = record_failure;
    record_expert_copies(&done, &copy);
    CHECK(copy.waits == 2 && last == cudaSuccess);
    copy.result = transfer_failure;
    expect_fatal([&] { record_expert_copies(&done, &copy); }, "transfer");
    CHECK(copy.waits == 3);
    copy.result = cudaSuccess;
    last = transfer_failure;
    expect_fatal([&] { record_expert_copies(&done, &copy); }, "transfer");

    done.result = transfer_failure;
    for (bool wait : {false, true})
        expect_fatal([&] { expert_copies_done(&done, wait); }, "transfer");
    done.result = cudaErrorNotReady;
    expect_fatal([&] { expert_copies_done(&done, true); }, "not ready");

    // Prefill must not publish old weights when a ring slot's submission fails.
    Stream upload;
    Event slot;
    int weight = 52, staged = 17;
    copy_expert(&staged, &weight, sizeof weight, &upload);
    record_expert_event(&slot, &upload);
    wait_expert_event(&upload, &slot);
    slot.result = cudaErrorNotReady;
    CHECK(!expert_copy_ready(&slot));
    slot.result = cudaSuccess;
    CHECK(expert_copy_ready(&slot) && staged == weight && slot.queries == 2 && upload.waits == 0);
    upload.result = transfer_failure;
    weight = 83;
    expect_fatal([&] { copy_expert(&staged, &weight, sizeof weight, &upload); }, "upload: transfer");
    CHECK(staged == 52);
    expect_fatal([&] { wait_expert_event(&upload, &slot); }, "stream wait: transfer");
    slot.record = record_failure;
    expect_fatal([&] { record_expert_event(&slot, &upload); }, "record: record");
    slot.result = transfer_failure;
    expect_fatal([&] { expert_copy_ready(&slot); }, "query: transfer");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "check failed: %s\n", e.what());
    return 1;
} catch (const Fatal& f) {
    std::fprintf(stderr, "unexpected fatal error: %s\n", f.message.c_str());
    return 1;
}
'''


@unittest.skipUnless(CMAKE, "CMake is required for the host C++ probe")
class ExpertCopies(unittest.TestCase):
    def test_transfer_fence(self):
        patch = (ROOT / "benchmark/qwen4_lite_upstream.patch").read_text(encoding="utf-8")

        def helpers(source, first, last):
            section = patch.split(f"+++ b/engine/src/{source}\n", 1)[1].split("\ndiff --git ", 1)[0]
            added = "\n".join(line[1:] for line in section.splitlines() if line.startswith("+"))
            start = added.index(first)
            end = added.index("\n}", added.index(last, start)) + 2
            return added[start:end]

        decode = helpers("program/generate.cpp", "static void wait_expert_copies(", "static bool expert_copies_done(")
        prefill = helpers("prefill/prefill.cpp", "inline void check_expert_transfer(", "inline bool expert_copy_ready(")
        with tempfile.TemporaryDirectory(prefix="expert-copy-") as tmp:
            directory = Path(tmp)
            (directory / "expert_copies.inc").write_text(decode + "\n" + prefill, encoding="utf-8")
            (directory / "probe.cpp").write_text(PROBE, encoding="utf-8")
            (directory / "CMakeLists.txt").write_text(PROJECT, encoding="utf-8")

            def run(*command):
                result = subprocess.run(command, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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
