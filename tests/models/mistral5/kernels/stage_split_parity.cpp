// tests/models/mistral5/kernels/stage_split_parity.cpp - moe_stage_plan's split on the card against split_experts on the
// host, on random routings of every window width: the pairs' tiers, and the staging slot of each staged expert.
#include "basalt/models/mistral5/kernels.hpp"
#include "next/calc/expert_split.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::next;
namespace m5 = basalt::models::mistral5;

namespace {

template <class T> T* card(size_t n) {
    void* p = nullptr;
    return cudaMalloc(&p, n * sizeof(T)) == cudaSuccess ? (T*) p : nullptr;
}
template <class T> void put(T* dst, const std::vector<T>& v) { cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); }
template <class T> std::vector<T> get(const T* src, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    constexpr int kExperts = 512;
    constexpr int64_t kStride = 4096;
    using addr = unsigned long long;
    auto *d_ids = card<int32_t>(kMaxPairs), *d_kind = card<int32_t>(kMaxPairs), *d_share = card<int32_t>(kMaxPairs + 1);
    auto *d_tab = card<addr>(kExperts), *d_src = card<addr>(kExperts), *d_eff = card<addr>(kExperts);
    uint8_t* const staging = (uint8_t*) (addr) (1ull << 40);   // an address only: the plan reads and writes no staging byte
    std::mt19937 rng(11);
    int cases = 0, bad = 0;
    for (int k : {4, 8, 16})
        for (int rows = 1; rows <= m5::kRows && rows * k <= m5::kMoePairs; ++rows)
            for (int round = 0; round < 24; ++round, ++cases) {
                const int n = rows * k, n_expert = round % 2 ? 32 : kExperts, on_card = (int) (rng() % 100);
                std::vector<addr> tab((size_t) n_expert), src((size_t) n_expert);
                for (auto& a : tab) a = (int) (rng() % 100) < on_card ? 4096 : 0;
                for (auto& a : src) a = rng() % 4 ? (1ull << 41) + (rng() % 4096) * 16 : 0;
                std::vector<int32_t> ids((size_t) n);
                for (auto& e : ids) e = (int32_t) (rng() % (unsigned) n_expert);
                const auto share = stage_share({85e3, 18e3, 15.0, 35.0}, 1 << (18 + round % 4), kMaxPairs, m5::kMoeStageMax);
                put(d_ids, ids), put(d_tab, tab), put(d_src, src), put(d_share, share);
                m5::moe_stage_plan(d_ids, rows, k, n_expert, d_tab, d_src, d_share, d_eff, staging, kStride, d_kind, nullptr);
                const auto kind = get(d_kind, (size_t) n);
                const auto eff = get(d_eff, (size_t) n_expert);
                const LayerSplit s = split_experts({ids.data(), rows, k, n_expert}, {tab.data(), src.data()}, share.data());
                std::vector<addr> want = tab;
                for (int g = 0; g < s.n_staged; ++g)
                    want[(size_t) s.staged[g]] = (addr) staging + (addr) (g * kStride) + (src[(size_t) s.staged[g]] & 127);
                bool same = eff == want;
                for (int i = 0; i < n; ++i) same = same && kind[(size_t) i] == (int32_t) s.tier[i];
                if (!same && ++bad <= 10) std::printf("FAIL %d rows of %d, %d experts\n", rows, k, n_expert);
            }
    for (void* p : {(void*) d_ids, (void*) d_kind, (void*) d_share, (void*) d_tab, (void*) d_src, (void*) d_eff}) cudaFree(p);
    if (cudaGetLastError() != cudaSuccess) ++bad;
    std::printf("stage split parity: %d of %d routings differ\n", bad, cases);
    return bad ? 1 : 0;
}
