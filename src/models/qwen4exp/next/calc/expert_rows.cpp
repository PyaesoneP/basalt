// src/models/qwen4exp/next/calc/expert_rows.cpp - see expert_rows.hpp.
#include "models/qwen4exp/next/calc/expert_rows.hpp"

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

std::vector<ExpertBatch> expert_batches(const std::vector<ExpertRows>& list, int pairs, int experts) {
    std::vector<ExpertBatch> out;
    for (size_t i = 0; i < list.size(); ++i) {
        if (out.empty() || out.back().pairs + list[i].count > pairs || (int) (i - out.back().first) == experts) out.push_back({i, i, list[i].first, 0});
        out.back().last = i + 1, out.back().pairs += list[i].count;
    }
    return out;
}

}  // namespace basalt::qwen4exp
