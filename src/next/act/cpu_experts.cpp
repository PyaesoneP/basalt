// src/next/act/cpu_experts.cpp - see cpu_experts.hpp.
#include "next/act/cpu_experts.hpp"

#include "basalt/platform/system.hpp"
#include "next/act/failure.hpp"

#include <chrono>
#include <string>

namespace basalt::next {
namespace cpu = kernels::cpu;

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
}  // namespace

CpuExperts::CpuExperts(core::FileExpertSource& src, const PoolStart& start, int most_rows)
    : src_(src), pool_(std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(start.workers, start.affinity_given, start.affinity), start.affinity)),
      acts_((size_t) most_rows), jobs_(kMaxPairs) {}

void CpuExperts::compute(int layer, const cpu::NativeFmt& format, const Routing& r, const PoolJobs& work, const float* rows, int64_t width,
                         float* results) {
    if (work.n_jobs == 0) return;
    const Clock::time_point t0 = Clock::now();
    const int64_t faults0 = platform::process_use().hard_faults;
    const uint8_t* blobs[kMaxPairs];
    bool pending[kMaxPairs];   // still being read from the drive
    src_.advise_cpu(layer, work.experts, work.n_experts);
    if (!src_.layer_blobs_start(layer, work.experts, work.n_experts, blobs, pending))
        throw Failure("layer " + std::to_string(layer) + ": an expert's bytes could not be read");

    // the jobs whose blobs are in RAM first: they are computed while the others are read
    int expert_of[kMaxPairs], n = 0, ready = 0;
    std::vector<bool> wanted(acts_.size(), false);
    for (const bool late : {false, true}) {
        for (int j = 0; j < work.n_jobs; ++j) {
            const PoolJobs::Job& from = work.jobs[j];
            if (pending[from.expert] != late) continue;
            cpu::ExpertJobMulti& job = jobs_[(size_t) n] = {};
            expert_of[n++] = from.expert;
            job.blob = blobs[from.expert];
            job.nt = from.rows;
            for (int i = 0; i < from.rows; ++i) {
                const size_t row = (size_t) (from.pair[i] / r.k);
                job.nact[i] = acts_[row].bytes;
                job.out[i] = results + (int64_t) from.pair[i] * width;
                wanted[row] = true;
            }
        }
        if (!late) ready = n;
    }
    for (size_t row = 0; row < wanted.size(); ++row)
        if (wanted[row]) cpu::native_quant_act(format, rows + (int64_t) row * width, acts_[row].bytes);

    double read_ms = 0;
    if (ready > 0) pool_->start_split_multi_native(format, jobs_.data(), ready);
    for (int at = ready; at < n;) {
        const Clock::time_point t1 = Clock::now();
        src_.blob_wait(expert_of[at]);
        read_ms += ms_since(t1);
        int end = at + 1;
        while (end < n && src_.blob_ready(expert_of[end])) ++end;
        if (at == ready && ready > 0) pool_->finish_split_multi_native();
        pool_->run_split_multi_native(format, jobs_.data() + at, end - at);
        at = end;
    }
    if (ready == n) pool_->finish_split_multi_native();

    const int64_t faults = platform::process_use().hard_faults - faults0;
    const double pool_ms = ms_since(t0) - read_ms;
    std::lock_guard<std::mutex> lk(mu_);
    counts_.cpu += work.pairs;
    counts_.read_ms += read_ms, counts_.pool_ms += pool_ms;
    ++counts_.visits;
    if (faults > 0) counts_.faults += faults, ++counts_.fault_visits, counts_.fault_pairs += work.pairs, counts_.fault_ms += pool_ms;
}

void CpuExperts::count_staged(int64_t pairs) {
    std::lock_guard<std::mutex> lk(mu_);
    counts_.staged += pairs;
}

ExpertCounts CpuExperts::counts() const {
    std::lock_guard<std::mutex> lk(mu_);
    ExpertCounts c = counts_;
    c.file_mb = (double) src_.file_read_bytes() / 1e6;
    c.file_blobs = src_.file_reads(), c.ram_blobs = src_.ram_reads();
    return c;
}

}  // namespace basalt::next
