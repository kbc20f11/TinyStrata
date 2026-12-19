#include "strata/intel/moe_route_policy.hpp"
#include "strata/intel/iq_batch.hpp"
#include <array>
#include <cstdio>
#include <initializer_list>
#include <stdexcept>

namespace p = strata::intel::moe_route_policy;
static int checks = 0;
static void check(bool ok) { ++checks; if (!ok) throw std::runtime_error("MoE route policy check failed"); }
template<class F> static void rejects(F f) { bool failed = false; try { f(); } catch (const std::invalid_argument&) { failed = true; } check(failed); }
static std::array<int32_t,256> uniform(int tokens, int active) {
    std::array<int32_t,256> result{};
    for (int slot = 0; slot < tokens * 8; ++slot) ++result[slot % active];
    return result;
}
static std::array<int32_t,256> recorded_route(int tokens, int mode) {
    std::array<int32_t,256> result{};
    for (int token = 0; token < tokens; ++token) {
        std::array<bool,256> seen{};
        for (int pick = 0; pick < 8; ++pick) {
            int shift = mode == 0 ? token * 3 : 0;
            if (mode == 2) shift = pick < 2 ? 0 : pick < 4 ? (token / 2) * 3 : pick < 6 ? (token / 3) * 3 : token * 3;
            const int id = 32 * pick + shift % 32;
            check(!seen[id]); seen[id] = true; ++result[id];
        }
    }
    return result;
}
static void iq_batches() {
    using namespace strata::intel;
    constexpr size_t matrix = 512 * 2048;
    const int32_t skew[] = {4096, 1, 100, 0, 11};
    const auto hot = plan_iq_batch(skew, 5, 4096, 2048, 512, 16 * matrix, 4096 * 512, 4096 * 2048);
    check(hot.experts == 1 && hot.slots == 4096);
    const auto input_bound = plan_iq_batch(skew, 5, 4096, 512, 2048, 16 * matrix, 4096 * 2048, 8192 * 512);
    check(input_bound.experts == 1 && input_bound.slots == 4096);
    const auto gap = plan_iq_batch(skew + 1, 4, 4096, 2048, 512, 16 * matrix, 4096 * 512, 4096 * 2048);
    check(gap.experts == 2 && gap.slots == 101);
    check(plan_iq_batch(skew + 1, 4, 4096, 2048, 512, matrix, 4096 * 512, 4096 * 2048).experts == 1);
    for (int tokens : {1024, 2048, 4096}) for (int mode : {0, 1, 2}) {
        const auto counts = recorded_route(tokens, mode);
        int total = 0;
        for (int first = 0; first < 256;) {
            if (!counts[first]) { ++first; continue; }
            const auto batch = plan_iq_batch(counts.data() + first, 256 - first, tokens, 2048, 512,
                                             16 * matrix, size_t(tokens) * 512, size_t(tokens) * 2048);
            check(batch.experts > 0 && batch.experts <= IqBatch::limit && batch.slots <= tokens);
            int row = 0;
            for (int e = 0; e < batch.experts; ++e) {
                check(counts[first + e] > 0 && batch.starts[e] == row);
                for (int token = 0; token < counts[first + e]; ++token, ++row)
                    check(batch.plan_index(row, tokens) == e * tokens + token);
            }
            check(row == batch.slots);
            total += row;
            first += batch.experts;
        }
        check(total == tokens * 8);
    }
}
int main() { try {
    iq_batches();
    check(!p::enabled(nullptr)); check(!p::enabled("0")); check(p::enabled("1"));
    for (const char* value : {"", "2", "true", "01", " 1", "1\n"}) rejects([&] { p::enabled(value); });
    for (int tokens : {512,1024}) {
        for (int mode = 0; mode < 3; ++mode) {
            const auto counts = recorded_route(tokens,mode);
            const auto route = p::analyze(counts.data(),256,tokens,8);
            check(route.slots == unsigned(tokens * 8));
            check(route.active == (mode == 0 ? 256 : mode == 1 ? 8 : 194));
            check(p::prefer_packed_q8(route) == (mode == 0 || (tokens == 512 && mode == 2)));
            auto permuted = counts;
            for (int i = 0; i < 256; ++i) permuted[(i * 73 + 19) % 256] = counts[i];
            check(p::prefer_packed_q8(p::analyze(permuted.data(),256,tokens,8)) == p::prefer_packed_q8(route));
        }
        for (bool separate : {false,true}) {
            check(p::measured_projection(separate ? 21 : 22,separate ? 2048 : 512,separate ? 512 : 2048,separate,true,tokens,256,8));
            check(!p::measured_projection(separate ? 21 : 22,separate ? 2048 : 512,separate ? 512 : 2048,separate,false,tokens,256,8));
        }
        for (int active : {8,191,192,239,240,256}) {
            const auto counts = uniform(tokens,active);
            const auto route = p::analyze(counts.data(),256,tokens,8);
            check(p::prefer_packed_q8(route) == (tokens == 512 ? active >= 192 : active >= 240));
        }
    }
    auto peak = uniform(1024,240);
    for (int target : {64,65}) {
        auto counts = peak; const int delta = target - counts[0]; counts[0] = target;
        for (int i = 0; i < delta; ++i) --counts[1 + i % 239];
        const auto route = p::analyze(counts.data(),256,1024,8);
        check(route.active == 240 && route.peak == target); check(p::prefer_packed_q8(route) == (target == 64));
    }
    for (int hot : {1024,1025}) {
        std::array<int32_t,256> counts{};
        const int hot_experts = hot == 1024 ? 2 : 3;
        counts[0] = 512; counts[1] = hot == 1024 ? 512 : 448;
        if (hot_experts == 3) counts[2] = 65;
        for (int slot = 0; slot < 4096 - hot; ++slot) ++counts[hot_experts + slot % (192 - hot_experts)];
        const auto route = p::analyze(counts.data(),256,512,8);
        check(route.active == 192 && route.hot_slots == unsigned(hot)); check(p::prefer_packed_q8(route) == (hot == 1024));
    }
    auto invalid = uniform(512,256); invalid[0] = -1; rejects([&] { p::analyze(invalid.data(),256,512,8); });
    invalid[0] = 513; rejects([&] { p::analyze(invalid.data(),256,512,8); });
    invalid.fill(0); rejects([&] { p::analyze(invalid.data(),256,512,8); });
    rejects([&] { p::analyze(nullptr,256,512,8); });
    for (int tokens : {0,1,128,511,513,1008,1023,1025,2147483647}) {
        check(!p::measured_projection(22,512,2048,false,true,tokens,256,8));
        rejects([&] { p::analyze(invalid.data(),256,tokens,8); });
    }
    check(!p::measured_projection(22,512,2048,false,true,512,256,4));
    check(!p::measured_projection(22,512,2048,false,true,512,64,8));
    check(!p::measured_projection(22,768,2048,false,true,512,256,8));
    check(!p::measured_projection(14,512,2048,false,true,512,256,8));
    check(!p::measured_projection(22,512,2048,true,true,512,256,8));
    check(!p::prefer_packed_q8({512,256,16,0,0}));
    check(!p::prefer_packed_q8({512,256,513,4096,0}));
    check(!p::prefer_packed_q8({1024,256,32,8192,8193}));
    const p::Recipe full{true,true,true,true,true};
    const p::Device b390{0x8086,0xB082,true,true};
    auto counts512 = uniform(512,256), counts1024 = uniform(1024,256);
    const auto route512 = p::analyze(counts512.data(),256,512,8);
    const auto route1024 = p::analyze(counts1024.data(),256,1024,8);
    const auto automatic = p::configure(nullptr,nullptr,full,b390);
    check(automatic.mode == p::Mode::Auto512 && automatic.adaptive());
    check(automatic.observe_tokens(512) && !automatic.observe_tokens(1024));
    check(p::select_packed_q8(automatic,route512) && !p::select_packed_q8(automatic,route1024));
    for (int tokens : {1,8,128,511,513,760,1008,1023,1025}) check(!automatic.observe_tokens(tokens));
    const auto research = p::configure("1","0",full,b390);
    check(research.mode == p::Mode::Research && research.observe_tokens(512) && research.observe_tokens(1024));
    check(p::select_packed_q8(research,route512) && p::select_packed_q8(research,route1024));
    const auto off = p::configure("0",nullptr,full,b390);
    check(!off.adaptive() && !off.observing() && !off.observe_tokens(512) && !off.observe_tokens(1024));
    const auto observe = p::configure("0","1",full,b390);
    check(!observe.adaptive() && observe.observe_tokens(512) && observe.observe_tokens(1024));
    check(!p::select_packed_q8(observe,route512) && !p::select_packed_q8(observe,route1024));
    const auto auto_stats = p::configure(nullptr,"1",full,b390);
    check(auto_stats.mode == p::Mode::Auto512 && auto_stats.observe_tokens(1024));
    check(!p::select_packed_q8(auto_stats,route1024) && p::select_packed_q8(auto_stats,route512));
    for (int missing = 0; missing < 5; ++missing) {
        auto recipe = full;
        const std::array<bool*,5> fields{&recipe.qwen,&recipe.interleaved,&recipe.mkl,&recipe.dp4a,&recipe.int8_xmx};
        *fields[missing] = false;
        const auto fallback = p::configure(nullptr,nullptr,recipe,b390);
        check(fallback.mode == p::Mode::Off && !fallback.observing());
        rejects([&] { p::configure("1",nullptr,recipe,b390); });
        rejects([&] { p::configure("0","1",recipe,b390); });
    }
    for (const auto device : {p::Device{},p::Device{0x8086,0xB082,true,false},p::Device{0x8086,0xB082,false,true},p::Device{0x8086,0x1234,true,true},p::Device{0x1002,0xB082,true,true}}) {
        check(p::configure(nullptr,nullptr,full,device).mode == p::Mode::Off);
        check(p::configure("1",nullptr,full,device).mode == p::Mode::Research);
    }
    for (const char* value : {"", "2", "true", "01", " 1", "1\n"}) {
        rejects([&] { p::configure(value,nullptr,full,b390); });
        rejects([&] { p::configure(nullptr,value,full,b390); });
    }
    std::printf("MoE route policy PASS checks=%d\n",checks);return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what());return 1; } }
