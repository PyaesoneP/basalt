// src/models/qwen4exp/next/act/warm.cpp - see warm.hpp.
#include "models/qwen4exp/next/act/warm.hpp"

#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/compiler.hpp"
#include "next/act/device.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

namespace {
constexpr int kAtOnce = 8;        // experts scored between two looks at `stop`
constexpr size_t kPage = 4096, kLine = 64;
static_assert(bk::kVerifyMaxT <= bk::cpu::kNibbleMostInputs, "a window's rows are scored in one call");
}  // namespace

Warm::Warm(bk::cpu::ExpertPool& pool, core::FileExpertSource& src, const Spec& spec, const Weights& weights, int most_rows)
    : pool_(pool), src_(src), spec_(spec), routers_(empty_guess((int) spec.layers.size(), spec.experts, spec.width)),
      scores_((size_t) most_rows * (size_t) spec.experts) {
    std::vector<uint16_t> values((size_t) spec.experts * (size_t) spec.width);
    for (size_t l = 0; l < weights.layers.size(); ++l) {
        const Matrix& router = weights.layers[l].ffn.router;
        next::check(cudaMemcpy(values.data(), router.w, values.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "a router's copy from the card");
        put_router(routers_, (int) l, values.data(), router.type == kTypeF16);
    }
}

void Warm::start(int layer, const uint8_t* blocks, int rows, const int32_t* slot) {
    stop();
    layer_ = layer, blocks_ = blocks, rows_ = rows, slot_ = slot, blob_ = nullptr;
    scored_.store(0, std::memory_order_relaxed), chosen_.store(false, std::memory_order_relaxed);
    pool_.idle_start([](void* self, int w, int n, const std::atomic<bool>& halt) { static_cast<Warm*>(self)->work(w, n, halt); }, this);
}

void Warm::work(int worker, int workers, const std::atomic<bool>& stop) {
    const int end = spec_.experts * (worker + 1) / workers;
    for (int e = spec_.experts * worker / workers; e < end && !stop.load(std::memory_order_relaxed); e += kAtOnce)
        bk::cpu::nibble_rows(router_of(routers_, layer_), blocks_, rows_, e, std::min(e + kAtOnce, end), scores_.data(), spec_.experts);
    if (scored_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers) {
        const int best = stop.load(std::memory_order_relaxed) ? -1 : likeliest_off_card(scores_.data(), rows_, spec_.experts, spec_.used, slot_);
        blob_ = best < 0 ? nullptr : src_.warm_blob(layer_, best);
        chosen_.store(true, std::memory_order_release);
    }
    while (!chosen_.load(std::memory_order_acquire)) {
        if (stop.load(std::memory_order_relaxed)) return;
        platform::cpu_relax();
    }
    if (blob_ != nullptr) read(worker, workers, stop);
}

/// This worker's share of the blob: of the rows that are computed first, then of the others.
void Warm::read(int worker, int workers, const std::atomic<bool>& stop) {
    const bk::cpu::NativeFmt& f = spec_.expert_fmt[(size_t) layer_];
    const size_t ends[] = {0, f.down_off, f.bytes};
    for (int part = 0; part < 2; ++part) {
        const size_t from = ends[part], to = ends[part + 1], share = ((to - from) / (size_t) workers + kLine) / kLine * kLine;
        const size_t end = std::min(to, from + share * ((size_t) worker + 1));
        for (size_t at = from + share * (size_t) worker; at < end; at += kLine) {
            if (at % kPage < kLine && stop.load(std::memory_order_relaxed)) return;
            (void) *(const volatile uint64_t*) (blob_ + at);
        }
    }
}

}  // namespace basalt::qwen4exp
