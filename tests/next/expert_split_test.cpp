// tests/next/expert_split_test.cpp - the expert split against the rule written out with sets, on random routings of every
// window width, and the staged counts of stage_share.
#include "next/calc/expert_counts.hpp"
#include "next/calc/expert_split.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace basalt::next;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok && ++failures <= 20) std::printf("FAIL %s\n", what);
}

/// The pool computes every pair of its tier once, an expert's rows in routing order, a job full before the next one.
void check_jobs(const Routing& r, const LayerSplit& split) {
    const PoolJobs p = pool_jobs(r, split);
    std::vector<int> times((size_t) (r.rows * r.k), 0), last((size_t) std::max(p.n_experts, 1), -1);
    std::vector<bool> open((size_t) std::max(p.n_experts, 1), true);
    int pairs = 0;
    for (int j = 0; j < p.n_jobs; ++j) {
        const PoolJobs::Job& job = p.jobs[j];
        check(job.rows >= 1 && job.rows <= kJobRows && open[(size_t) job.expert], "a job's rows");
        open[(size_t) job.expert] = job.rows == kJobRows;
        for (int i = 0; i < job.rows; ++i, ++pairs) {
            check(r.ids[job.pair[i]] == p.experts[job.expert] && job.pair[i] > last[(size_t) job.expert], "a job's pairs");
            last[(size_t) job.expert] = job.pair[i];
            ++times[(size_t) job.pair[i]];
        }
    }
    check(pairs == p.pairs, "the count of pairs");
    for (int i = 0; i < r.rows * r.k; ++i) {
        const bool wants = split.tier[i] == Tier::Cpu && r.ids[i] >= 0 && r.ids[i] < r.n_expert;
        check(times[(size_t) i] == (wants ? 1 : 0), "each of the pool's pairs once");
    }
}

/// The rule in words: distinct misses in routing order; of those the card can copy and that no row names twice where they
/// first appear, the last share[misses] are staged.
LayerSplit plain(const Routing& r, const Residency& at, const std::vector<int32_t>& share) {
    std::vector<int32_t> misses, eligible;
    std::set<int32_t> seen;
    for (int row = 0; row < r.rows; ++row)
        for (int c = 0; c < r.k; ++c) {
            const int32_t* ids = r.ids + row * r.k;
            const int32_t e = ids[c];
            if (e < 0 || e >= r.n_expert || at.card[e] || !seen.insert(e).second) continue;
            misses.push_back(e);
            if (at.ram && at.ram[e] && std::count(ids, ids + r.k, e) == 1) eligible.push_back(e);
        }
    const size_t want = std::min(eligible.size(), (size_t) share[misses.size()]);
    const std::vector<int32_t> staged(eligible.end() - (long) want, eligible.end());
    LayerSplit s;
    s.n_staged = (int) want;
    std::copy(staged.begin(), staged.end(), s.staged);
    for (int i = 0; i < r.rows * r.k; ++i) {
        const int32_t e = r.ids[i];
        const bool valid = e >= 0 && e < r.n_expert;
        s.tier[i] = valid && at.card[e] ? Tier::Card
                    : std::count(staged.begin(), staged.end(), e) ? Tier::Staged : Tier::Cpu;
    }
    return s;
}

void random_routings() {
    std::mt19937 rng(7);
    const StageRates rates{85e3, 18e3, 15.0, 35.0};
    for (int k : {1, 6, 8, 10, 16})
        for (int rows = 1; rows * k <= kMaxPairs && rows <= 16; ++rows)
            for (int round = 0; round < 40; ++round) {
                const int n_expert = round % 2 ? 32 : 512, on_card = (int) (rng() % 100), in_ram = (int) (rng() % 120);
                std::vector<unsigned long long> card((size_t) n_expert), ram((size_t) n_expert);
                for (auto& a : card) a = (int) (rng() % 100) < on_card ? 4096 : 0;
                for (auto& a : ram) a = (int) (rng() % 100) < in_ram ? 8192 : 0;
                std::vector<int32_t> ids((size_t) (rows * k));
                for (auto& e : ids) e = (int32_t) (rng() % (unsigned) (n_expert + 1)) - (rng() % 50 == 0 ? n_expert + 1 : 0);
                const Routing r{ids.data(), rows, k, n_expert};
                const Residency at{card.data(), round % 5 ? ram.data() : nullptr};
                const auto share = stage_share(rates, 1 << (18 + round % 4), kMaxPairs, 1 + round % 16);
                const LayerSplit a = split_experts(r, at, share.data()), b = plain(r, at, share);
                check(a.n_staged == b.n_staged, "the staged count");
                check(std::equal(a.staged, a.staged + a.n_staged, b.staged), "the staged experts and their slots");
                check(std::equal(a.tier, a.tier + rows * k, b.tier), "the tiers");
                check_jobs(r, a);
            }
}

void shares() {
    const StageRates rates{85e3, 18e3, 15.0, 35.0};
    const int64_t blob = 1 << 20;
    const auto share = stage_share(rates, blob, 64, 5);
    check(share.size() == 65 && share[0] == 0, "no miss stages nothing");
    const auto time = [&](int m, int s) {
        const double pool = 15.0 + (m - s) * (double) blob / 85e3;
        return s == 0 ? pool : std::max(pool, 35.0 + s * (double) blob / 18e3);
    };
    for (int m = 1; m <= 64; ++m)
        for (int s = 0; s <= std::min(m, 5); ++s) {
            check(time(m, share[(size_t) m]) <= time(m, s), "a better count exists");
            check(s >= share[(size_t) m] || time(m, s) > time(m, share[(size_t) m]), "a tie keeps the smaller count");
        }
    check(stage_share(rates, blob, 64, 0) == std::vector<int32_t>(65, 0), "no slots stage nothing");
}

void light() {
    const int32_t ids[] = {3, 5, 7, -1, 5, 3, 8, 9};
    const float share[] = {.5f, .1f, .1f, 0, .2f, .05f, .1f, .3f};
    const Routing r{ids, 2, 4, 16};
    LayerSplit s;
    for (int i = 0; i < 8; ++i) s.tier[i] = Tier::Cpu;
    s.tier[3] = Tier::None, s.tier[6] = Tier::Card;
    check(light_experts(r, s, share, .15f) == std::vector<int32_t>{7}, "light in every pair, and the pool's");
    check(light_experts(r, s, share, .25f) == std::vector<int32_t>({5, 7}), "light by its heaviest pair");
    check(light_experts(r, s, share, 0).empty(), "nothing is light without a bound");
    for (const int i : {1, 2, 4}) s.tier[i] = Tier::None;
    const PoolJobs p = pool_jobs(r, s);
    check(p.n_experts == 2 && p.pairs == 3, "the pool leaves out what nobody computes");
}

void counts() {
    const ExpertCounts was{10, 0, 100, 1, 50, 4}, now{40, 10, 250, 3, 110, 24};
    check(work_text(now, was, 7, 2) ==
              "expert pairs: 30 on the card, 10 staged, 150 on the CPU (21.1% on the card); the CPU waited 2 ms on blobs and computed 60 ms "
              "(400 us a pair), 20 pages read from the drive; drafter steps 7 (2 saved)", "the log's line on the experts' work");
    check(work_text(now, now, 7, 2).empty(), "nothing done, nothing to tell");
    ExpertCounts less = now;
    less.none = 6;
    check(work_text(less, was, 7, 2) == work_text(now, was, 7, 2) + "; 6 left out", "the pairs left out");
}

}  // namespace

int main() {
    random_routings();
    shares();
    light();
    counts();
    std::printf("expert split: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
