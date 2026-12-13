// Windows CPU regression for the patched SYCL PLE reader (Strata #9493).
// Build with C++20, /Iengine/include /Iengine/sycl/src and engine/sycl/src/ngram/ple_reader.cpp.
// Run in a temporary working directory. All successful reads use real overlapped I/O.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "strata/ngram/ple_reader.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>
#include <thread>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

static thread_local bool fail_slab;
static std::atomic<uint64_t> completions;

static void* test_alloc(void* addr, SIZE_T bytes, DWORD flags, DWORD protection) {
    if (fail_slab) {
        fail_slab = false;
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    return VirtualAlloc(addr, bytes, flags, protection);
}

static BOOL test_wait(HANDLE port, OVERLAPPED_ENTRY* entries, ULONG count, ULONG* got, DWORD ms, BOOL alertable) {
    const BOOL ok = GetQueuedCompletionStatusEx(port, entries, count, got, ms, alertable);
    if (ok) for (ULONG i = 0; i < *got; ++i)
        if (entries[i].lpOverlapped) ++completions;
    return ok;
}

// Limit the hooks to the DirectFile implementation, leaving all other allocations untouched.
#define VirtualAlloc test_alloc
#define GetQueuedCompletionStatusEx test_wait
#include "platform/direct_file.cpp"
#undef GetQueuedCompletionStatusEx
#undef VirtualAlloc

static void exercise(const std::string& path, bool threaded) {
    using namespace strata::ngram;
    PleReader reader;
    std::string err;
    auto fail_open = [&] {
        fail_slab = true;
        CHECK(!reader.open(path, 0, 256, 2, 0, err, threaded));
        CHECK(!fail_slab && !reader.is_open() && err.find("allocate read buffers") != std::string::npos);
        reader.close();
    };
    auto read = [&] {
        CHECK(reader.open(path, 0, 256, 2, 0, err, threaded));
        const uint32_t rows[] = {0, 45, 255}; // row 45 crosses a 4 KiB boundary
        uint8_t out[3 * ROW_BYTES];
        CHECK(reader.collect(reader.issue(rows, 3, out), err));
        for (size_t i = 0; i < sizeof out; ++i)
            CHECK(out[i] == uint8_t(rows[i / ROW_BYTES] * ROW_BYTES + i % ROW_BYTES));
    };
    fail_open();
    read();
    reader.close();
    CHECK(!reader.open(path, 0, 10000, 2, 0, err, threaded));
    CHECK(!reader.is_open() && err.find("past the end") != std::string::npos);
    read();
    const uint64_t prior = reader.snapshot().reads;
    const auto before = completions.load();
    const uint32_t rows[] = {0, 50, 100, 150, 200, 250};
    uint8_t out[6 * ROW_BYTES]{};
    // Leave six pages for two slots. Closing cancels queued jobs but must reap issued reads.
    if (threaded) reader.set_injected_delay_us(100000);
    const auto abandoned = reader.issue(rows, 6, out);
    while (reader.snapshot().reads == prior) std::this_thread::yield();
    reader.close();
    const auto issued = reader.snapshot().reads - prior;
    CHECK(issued >= 2 && issued < 6 && completions.load() - before == issued);
    CHECK(!reader.is_open());
    fail_open();
    reader.set_injected_delay_us(0);
    read();
    CHECK(!reader.collect(abandoned, err) && err.find("unknown ticket") != std::string::npos);
    reader.close();
    std::printf("PASS threaded=%d: failed slab x2, invalid table, read x3, drained %llu, cancelled %llu, reload\n",
                int(threaded), static_cast<unsigned long long>(issued), static_cast<unsigned long long>(6 - issued));
}

int main() try {
    const std::string path = "ple-sycl-" + std::to_string(GetCurrentProcessId()) + ".bin";
    CHECK(!std::filesystem::exists(path));
    std::ofstream file(path, std::ios::binary);
    for (int i = 0; i < 6 * 4096; ++i) file.put(char(i & 255));
    file.close();
    CHECK(file);
    for (bool threaded : {false, true}) {
        auto result = std::async(std::launch::async, exercise, path, threaded);
        if (result.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            std::fprintf(stderr, "TIMEOUT threaded=%d: PLE reader did not recover in 5s\n", int(threaded));
            std::_Exit(2);
        }
        result.get();
    }
    CHECK(std::filesystem::remove(path));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
