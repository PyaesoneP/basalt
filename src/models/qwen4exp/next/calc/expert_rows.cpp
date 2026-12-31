// src/models/qwen4exp/next/calc/expert_rows.cpp - see expert_rows.hpp.
#include "models/qwen4exp/next/calc/expert_rows.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>

namespace basalt::qwen4exp {

std::vector<ExpertRows> rows_by_expert(const int32_t* ids, int rows, int used, int experts, int32_t* pair_at, int32_t* row_of) {
    std::vector<int> next((size_t) experts, 0);
    for (int i = 0; i < rows * used; ++i) {
        if (ids[i] < 0 || ids[i] >= experts) return {};
        ++next[(size_t) ids[i]];
    }
    std::vector<ExpertRows> list;
    int first = 0;
    for (int e = 0; e < experts; ++e) {
        const int count = next[(size_t) e];
        next[(size_t) e] = first;
        if (count > 0) list.push_back({e, first, count});
        first += count;
    }
    for (int row = 0, i = 0; row < rows; ++row)
        for (int k = 0; k < used; ++k, ++i) {
            const int place = next[(size_t) ids[i]]++;
            pair_at[i] = place, row_of[place] = row;
        }
    return list;
}

void write_list(const std::vector<ExpertRows>& list, const std::vector<uint64_t>& blobs, int32_t* first_pair, unsigned long long* blob_at) {
    for (size_t i = 0; i < list.size(); ++i) first_pair[i] = list[i].first, blob_at[i] = blobs[i];
    first_pair[list.size()] = list.back().first + list.back().count;
}

std::vector<ExpertBatch> expert_batches(const std::vector<ExpertRows>& list, const std::vector<int64_t>& entry, int pairs, int experts, int64_t span) {
    std::vector<ExpertBatch> out;
    for (size_t i = 0; i < list.size(); ++i) {
        const auto far = [&](const ExpertBatch& b) { return entry[i] >= 0 && b.upto > 0 && entry[i] + 1 - b.from > span; };
        if (out.empty() || out.back().pairs + list[i].count > pairs || (int) (i - out.back().first) == experts || far(out.back()))
            out.push_back({i, i, list[i].first, 0});
        ExpertBatch& b = out.back();
        b.last = i + 1, b.pairs += list[i].count;
        if (entry[i] >= 0) b.from = b.upto > 0 ? b.from : entry[i], b.upto = entry[i] + 1;
    }
    return out;
}

bool on_fp4_cores(const Spec& s) {
    const bool size = (s.width == 2560 && s.ff == 640) || (s.width == 2048 && s.ff == 512);   // (moe_fp4.hpp's with two terms)
    return size && std::all_of(s.expert_fmt.begin(), s.expert_fmt.end(), [](const bk::cpu::NativeFmt& f) {
        return f.gu_type == GGML_TYPE_NVFP4 && f.up_type == f.gu_type && f.d_type == f.gu_type && f.tail > 0;
    });
}

}  // namespace basalt::qwen4exp
