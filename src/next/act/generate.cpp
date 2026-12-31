// src/next/act/generate.cpp - see generate.hpp.
#include "next/act/generate.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace basalt::next {

void generate(Engine& engine, const Options& o, const std::vector<int32_t>& prompt, const std::vector<int32_t>& eos) {
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    Drawing d;
    d.how.greedy = !o.has("--seed") || o.greedy;
    d.how.temperature = d.how.greedy ? 0.f : (float) o.temperature;
    d.how.top_k = (int) o.top_k, d.how.top_p = (float) o.top_p, d.how.seed = o.seed;

    const int64_t before = (int64_t) prompt.size() - 1;
    const auto t0 = Clock::now();
    engine.read(prompt.data(), before, 0, before, {}, {}, {});
    const double read_s = since(t0);
    int32_t token = prompt.back();
    int64_t made = 0;
    double first_s = 0;
    for (const int64_t room = std::min(o.max_new, engine.facts().context - before); made < room;) {
        d.how.counter = (uint64_t) made;
        token = engine.window(&token, 1, before + made, d).picks[0];
        std::printf("%d ", token);
        if (++made == 1) first_s = since(t0);
        if ((o.stop_eos || o.has("--eos-ids")) && std::find(eos.begin(), eos.end(), token) != eos.end()) break;
    }
    std::printf("\n");
    log::info("basalt generate", "prompt %zu tokens in %.2f s (%.1f tok/s); %lld tokens drawn, %.2f tok/s after the first",
              prompt.size(), read_s, (double) before / std::max(read_s, 1e-9), (long long) made,
              (double) std::max<int64_t>(made - 1, 0) / std::max(since(t0) - first_s, 1e-9));
    log::info("basalt generate", "%s", engine.work_line().c_str());
}

}  // namespace basalt::next
