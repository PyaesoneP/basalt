// src/program/auto_plan.cpp - see auto_plan.hpp.
#include "basalt/program/auto_plan.hpp"

#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdio>

namespace basalt::program {

namespace {
constexpr double kGiB = 1073741824.0;
}  // namespace

const char* auto_affinity_name(AutoAffinity a) {
    return a == AutoAffinity::All ? "all" : a == AutoAffinity::Auto ? "auto" : "p-cores";
}

int auto_pool_workers(const AutoInputs& in, AutoAffinity affinity) {
    return basalt::kernels::cpu::auto_pool_workers(in.worker_cores, in.p_cores, in.e_cores, in.hybrid, in.cpu_quota,
                                                   affinity == AutoAffinity::All ? basalt::kernels::cpu::PoolAffinity::All
                                                   : affinity == AutoAffinity::PCores ? basalt::kernels::cpu::PoolAffinity::PCores
                                                                                      : basalt::kernels::cpu::PoolAffinity::Auto);
}

AutoPlan choose_auto(const AutoInputs& in) {
    const AutoGiven& g = in.given;
    AutoPlan p;

    // Resident: what fits, capped at the complement and its optional copies.
    if (g.resident) {
        p.resident_gb = g.resident_gb;
        p.resident_bytes = (uint64_t) (g.resident_gb * kGiB);
        p.resident_src = AutoSource::Given;
    } else {
        // experts left in the file read through the OS file cache, which keeps its floor beside the copy's
        const uint64_t floor =
            in.floor_bytes + basalt::core::file_cache_keep(in.ram_available, in.floor_bytes, false, in.complement, in.file_cache);
        const uint64_t room = in.ram_available > floor ? in.ram_available - floor : 0;
        p.resident_bytes = (std::min)(room, in.complement + in.extra);
        p.resident_gb = (double) p.resident_bytes / kGiB;
    }

    if (g.pool_affinity) {
        p.pool_affinity = g.pool_affinity_value;
        p.pool_affinity_src = AutoSource::Given;
    } else {
        p.pool_affinity = AutoAffinity::Auto;
    }

    if (g.pool_workers && g.pool_workers_value > 0) {
        p.pool_workers = g.pool_workers_value;
        p.pool_workers_src = AutoSource::Given;
    } else {
        p.pool_workers = auto_pool_workers(in, p.pool_affinity);
    }
    return p;
}

std::string auto_flags_line(const AutoPlan& p) {
    std::string out;
    auto add = [&](const std::string& s) { out += out.empty() ? "auto flags: " : ", "; out += s; };
    char buf[64];
    if (p.resident_src == AutoSource::Auto) {
        std::snprintf(buf, sizeof buf, "resident %.1f GB", p.resident_gb);
        add(buf);
    }
    if (p.pool_affinity_src == AutoSource::Auto) add(std::string("pool-affinity ") + auto_affinity_name(p.pool_affinity));
    if (p.pool_workers_src == AutoSource::Auto) {
        std::snprintf(buf, sizeof buf, "pool-workers %d", p.pool_workers);
        add(buf);
    }
    return out;
}

}  // namespace basalt::program
