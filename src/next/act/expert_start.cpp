// src/next/act/expert_start.cpp - see expert_start.hpp.
#include "next/act/expert_start.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "next/act/failure.hpp"
#include "next/data/memory.hpp"

namespace basalt::next {

ExpertStart expert_start(const Options& o, const char* tag, int layers, int experts, const std::string& shipped) {
    ExpertStart start;
    start.direct_cache = (uint64_t) (o.direct_cache_gib * (double) kGiB);
    start.pool.workers = (int) o.pool_workers, start.pool.affinity_given = o.has("--pool-affinity");
    if (o.pool_affinity == "p-cores") start.pool.affinity = kernels::cpu::PoolAffinity::PCores;
    if (o.pool_affinity == "all") start.pool.affinity = kernels::cpu::PoolAffinity::All;

    int64_t slots = 0;
    uint64_t bytes = 0;
    std::string err;
    const auto read = [&](const std::string& path) {
        if (!core::read_expert_profile(core::FileRange(path), layers, experts, start.ranking, slots, err)) return false;
        log::info(tag, "expert profile %s: %zu ranked pairs", path.c_str(), start.ranking.size());
        return true;
    };
    start.save_to = o.expert_profile_save;
    if (!start.save_to.empty() && platform::file_size(start.save_to, bytes) && bytes > 0) {
        if (read(start.save_to)) return start;
        log::warn(tag, "%s not used and not written over (%s): give this model its own --expert-profile-save", start.save_to.c_str(), err.c_str());
        start.save_to.clear(), start.ranking.clear();
    }
    const bool ships = !shipped.empty() && platform::file_size(shipped, bytes);
    const std::string given = !o.expert_profile.empty() ? o.expert_profile : ships ? shipped : std::string();
    if (given.empty()) log::info(tag, "no expert profile: nothing is ranked at the start");
    else if (!read(given)) throw Failure(err);
    return start;
}

}  // namespace basalt::next
