// CPU regressions for Strata #9486 and #9493 against the patched Qwen4 source.
// Build as C++20 with engine/include and {ngram/ple_reader,platform/direct_file}.cpp
// from engine/src for CUDA/HIP or engine/sycl/src for Intel.
// Run with "cache" or "ple" in a temporary working directory. No GPU or model is needed.
#include "strata/core/conversation_cache.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <new>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

// Fail only the selected allocation in the current put, never the I/O worker.
static thread_local int fail_at = 0;
void* operator new(std::size_t n) {
    if (fail_at > 0 && --fail_at == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static strata::core::SavedConversation conversation(int id) {
    strata::core::SavedConversation image;
    image.live.ids = {id, id + 1, id + 2};
    image.live.gdn.resize(64, 7);
    image.checkpoints.resize(2);
    image.checkpoints[0].ids = {id};
    image.checkpoints[1].ids = {id, id + 1};
    return image;
}

static void cache_test() {
    int failures = 0;
    // Cross deque block boundaries on both MSVC and libstdc++.
    for (int count = 0; count <= 128; ++count) {
        for (int nth = 1; ; ++nth) {
            strata::core::ConversationCache cache(1 << 24, 256);
            for (int i = 0; i < count; ++i) CHECK(cache.put(conversation(i)));
            auto image = conversation(count);
            const auto old_bytes = cache.bytes(), added = image.bytes();
            bool caught = false;
            fail_at = nth;
            try { CHECK(cache.put(std::move(image))); }
            catch (const std::bad_alloc&) { caught = true; }
            fail_at = 0;
            if (caught) {
                ++failures;
                CHECK(cache.size() == size_t(count) && cache.bytes() == old_bytes);
                CHECK(image.live.ids == conversation(count).live.ids && image.live.gdn.size() == 64);
                CHECK(cache.put(std::move(image)));
            }
            CHECK(cache.size() == size_t(count + 1) && cache.bytes() == old_bytes + added);
            for (int i = 0; i <= count; ++i) {
                const auto match = cache.best(std::vector<int32_t>{i, i + 1, i + 2, 42}, {}, true);
                CHECK(match.live && match.tokens == 3 && match.serial == uint64_t(i + 1));
                const auto* saved = cache.find(match.serial);
                CHECK(saved && saved->live.ids == conversation(i).live.ids);
            }
            if (!caught) break;

            // A sibling borrows the retried entry's root. Keep its donor while
            // evicting other serials, then resume the donor and remove it too.
            const auto donor = cache.best(std::vector<int32_t>{count, 500, 501}, {}, true);
            CHECK(donor.tokens == 1 && donor.serial == uint64_t(count + 1) && cache.borrows(donor));
            cache.guard(donor.serial);
            auto sibling = conversation(count);
            sibling.live.ids = {count, 500, 501};
            sibling.checkpoints[1].ids = {count, 500};
            CHECK(cache.put(std::move(sibling)));
            const auto branch = cache.best(std::vector<int32_t>{count, 500, 501, 42}, {}, true);
            CHECK(branch.live && branch.tokens == 3 && branch.serial == donor.serial + 1);
            for (int i = 0; i <= count; ++i) CHECK(cache.evict_oldest());
            CHECK(!cache.evict_oldest() && !cache.find(branch.serial));
            CHECK(cache.size() == 1 && cache.bytes() == added);
            const auto resumed = cache.best(std::vector<int32_t>{count, count + 1, count + 2, 42}, {}, true);
            CHECK(resumed.live && resumed.serial == donor.serial && resumed.tokens == 3);
            cache.unguard();
            CHECK(cache.evict_oldest() && cache.size() == 0 && cache.bytes() == 0);
        }
    }
    CHECK(failures > 0);
    std::printf("cache: %d allocation failures retried, all serials intact\n", failures);
}

static void read_table(const std::string& path, bool threaded) {
    strata::ngram::PleReader reader;
    std::string err;
    for (int pass = 0; pass < 2; ++pass) {
        CHECK(reader.open(path, 0, 256, 16, 0, err, threaded));
        const uint32_t rows[] = {0, 45, 255}; // row 45 crosses a 4 KiB page
        uint8_t data[3 * strata::ngram::ROW_BYTES];
        CHECK(reader.collect(reader.issue(rows, 3, data), err));
        for (size_t i = 0; i < sizeof(data); ++i) {
            constexpr auto width = strata::ngram::ROW_BYTES;
            CHECK(data[i] == uint8_t(rows[i / width] * width + i % width));
        }
        reader.close();
        if (!pass) {
            CHECK(!reader.open(path, 0, 10000, 16, 0, err, threaded));
            CHECK(!reader.is_open() && err.find("past the end") != std::string::npos);
            reader.close();
        }
    }
}

int main(int argc, char** argv) try {
    CHECK(argc == 2);
    if (std::string(argv[1]) == "cache") { cache_test(); return 0; }
    CHECK(std::string(argv[1]) == "ple");
    const std::string path = "ple-recovery/table.bin";
    CHECK(std::filesystem::create_directory("ple-recovery"));
    std::ofstream file(path, std::ios::binary);
    for (int i = 0; i < 6 * 4096; ++i) file.put(char(i & 255));
    file.close();
    CHECK(file);
    for (bool threaded : {false, true}) {
        auto work = std::async(std::launch::async, read_table, path, threaded);
        if (work.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
            std::fprintf(stderr, "PLE reopen timed out (threaded=%d)\n", int(threaded));
            std::_Exit(1);
        }
        work.get();
        std::printf("PLE: failed reopen, retry and byte check passed (threaded=%d)\n", int(threaded));
    }
    std::filesystem::remove(path);
    std::filesystem::remove("ple-recovery");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
