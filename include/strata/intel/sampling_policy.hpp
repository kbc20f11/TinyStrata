#pragma once
#include "strata/intel/speculative_distribution.hpp"
#include "strata/intel/host_profile.hpp"
#include "strata/qwen35/clover_decode.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

namespace strata::intel::sampling_policy {
// Same host sampling policy as the existing Qwen engine: penalties, top-k,
// temperature, min-p and top-p. This does not add a speculative approximation.
struct Sampling {
    float temperature = 0, top_p = 1, min_p = 0, repeat = 1, frequency = 0, presence = 0;
    int top_k = 20, last_n = 0;
    uint64_t seed = 0;
    bool clover = false;
};
struct Scratch {
    std::vector<float> adjusted;
    std::vector<int> candidates;
};

// A compact draft supplies sorted unique real token IDs, one per logit. A null
// mapping retains the full-vocabulary engine's original policy and tie order.
inline speculative_distribution::Distribution sampling_distribution(const float* logits, int count, const Sampling& s,
                                                                     const std::vector<int>& history,
                                                                     const int32_t* token_ids = nullptr, Scratch* scratch = nullptr) {
    namespace hp = host_profile;
    const bool compact = token_ids != nullptr && !hp::force_target;
    hp::Scope profile_total(compact ? hp::DraftTotal : hp::TargetTotal);
    auto phase_start = hp::now();
    Scratch local;
    auto& buffers = scratch ? *scratch : local;
    const bool needs_penalties=s.clover||(s.last_n&&(s.repeat!=1||s.frequency!=0||s.presence!=0));
    const float* values=logits;
    if(!scratch||needs_penalties){
        buffers.adjusted.assign(logits,logits+count);
        values=buffers.adjusted.data();
    }
    auto phase_end = hp::now();
    hp::add(compact ? hp::DraftCopy : hp::TargetCopy, phase_start, phase_end);
    phase_start = phase_end;
    if (s.clover) {
        if (token_ids) throw std::invalid_argument("Clover D0 requires full target vocabulary");
        strata::qwen35::clover_decode::PenaltyOptions controls;
        controls.presence = s.presence;
        controls.frequency = s.frequency;
        controls.repetition = s.repeat;
        strata::qwen35::clover_decode::apply_penalties(buffers.adjusted, history, controls);
    } else if (s.last_n && (s.repeat != 1 || s.frequency != 0 || s.presence != 0)) {
        std::map<int, int> counts;
        const size_t first = s.last_n < 0 || size_t(s.last_n) >= history.size() ? 0 : history.size() - size_t(s.last_n);
        for (size_t i = first; i < history.size(); ++i) ++counts[history[i]];
        for (const auto [id, seen] : counts) {
            size_t row = size_t(id);
            if (token_ids) {
                const auto position = std::lower_bound(token_ids, token_ids + count, id);
                if (position == token_ids + count || *position != id) continue;
                row = size_t(position - token_ids);
            }
            float& value = buffers.adjusted[row];
            value = value > 0 ? value / s.repeat : value * s.repeat;
            value -= seen * s.frequency + s.presence;
        }
    }
    phase_end = hp::now();
    hp::add(compact ? hp::DraftPenalties : hp::TargetPenalties, phase_start, phase_end);
    phase_start = phase_end;
    if (s.temperature <= 0) {
        const int row = int(std::max_element(values, values+count)-values);
        hp::add(compact ? hp::DraftRank : hp::TargetRank, phase_start, hp::now());
        return {{token_ids ? token_ids[row] : row}, {1.}};
    }
    const int k = std::min(s.top_k > 0 ? s.top_k : 64, count);
    auto& indices=buffers.candidates;
    indices.resize(size_t(count));
    for (int i = 0; i < count; ++i) indices[size_t(i)] = i;
    phase_end = hp::now();
    hp::add(compact ? hp::DraftIndices : hp::TargetIndices, phase_start, phase_end);
    phase_start = phase_end;
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(), [&](int a, int b) { return values[a] > values[b]; });
    phase_end = hp::now();
    hp::add(compact ? hp::DraftRank : hp::TargetRank, phase_start, phase_end);
    phase_start = phase_end;
    std::vector<double> probabilities(size_t(k), 0);
    const double maximum = values[indices[0]];
    double total = 0;
    for (int i = 0; i < k; ++i) total += probabilities[size_t(i)] = std::exp((values[indices[size_t(i)]] - maximum) / s.temperature);
    int keep = k;
    double cumulative = 0;
    for (int i = 0; i < k; ++i) {
        if (probabilities[size_t(i)] < s.min_p * probabilities[0]) { keep = i; break; }
        cumulative += probabilities[size_t(i)] / total;
        if (cumulative >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max(1, keep);
    probabilities.resize(size_t(keep));
    std::vector<int> ranked;
    if(scratch)ranked.assign(indices.begin(),indices.begin()+keep);
    else{indices.resize(size_t(keep));ranked=std::move(indices);}
    if (token_ids) for (int& id : ranked) id = token_ids[id];
    hp::add(compact ? hp::DraftFilter : hp::TargetFilter, phase_start, hp::now());
    return {std::move(ranked), std::move(probabilities)};
}

inline int sample(const float* logits, int count, const Sampling& s, const std::vector<int>& history,
                  std::mt19937_64& rng, const int32_t* token_ids = nullptr, Scratch* scratch = nullptr) {
    const auto distribution = sampling_distribution(logits, count, s, history, token_ids,scratch);
    host_profile::Scope draw(token_ids ? host_profile::DraftDraw : host_profile::TargetDrawVerify);
    return s.temperature <= 0 ? distribution.tokens[0] : distribution.draw(rng);
}
}
