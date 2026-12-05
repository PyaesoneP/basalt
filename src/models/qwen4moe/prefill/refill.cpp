// src/models/qwen4moe/prefill/refill.cpp - Prefill::fill_slots (include/basalt/models/qwen4moe/prefill/prefill.hpp).
#include "state.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <string>
#include <vector>

namespace basalt::prefill {

bool Prefill::fill_slots(const int32_t* experts, const int32_t* slots, size_t n, core::ExpertCache& cache,
                         std::string& err) {
    if (n == 0) return true;
    Impl& m = *impl_;
    if (m.src == nullptr || !m.stager) {
        err = "prefill: no expert source to refill the lent slots from";
        return false;
    }
    const core::OnDevice od(m.device);
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const int64_t NE = m.g->n_expert;
    // the experts the arena holds page-locked are copied straight from it; the stager reads the others side by side
    // into its pinned ring, from the model file where they live there
    std::vector<int> job_of(n, -1);
    std::vector<Stager::Job> js;
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = experts[i] / NE;
        const int32_t e = (int32_t) (experts[i] % NE);
        if (m.src->pinned(l, e)) continue;
        job_of[i] = (int) js.size();
        Stager::Job pj{nullptr, 0};
        if (make_piece_job(*m.src, l, e, pj)) {   // EXL3: the stager reads the expert's roles from the file
            js.push_back(pj);
            continue;
        }
        const uint8_t* b = m.src->blob(l, e);
        if (b == nullptr) {
            err = "prefill: the expert source has no blob for a lent slot";
            return false;
        }
        js.push_back(make_job(*m.src, l, e, b, (size_t) lay.blob_bytes(l)));
    }
    m.stager->finish();
    if (!js.empty()) m.stager->start(std::move(js));
    bool ok = true;
    for (size_t i = 0; i < n && ok; ++i) {
        const int64_t l = experts[i] / NE;
        const size_t bytes = (size_t) lay.blob_bytes(l);
        uint8_t* dst = cache.device_slot(slots[i]);
        if (dst == nullptr) {
            err = "prefill: a lent slot outside the expert cache";
            ok = false;
            break;
        }
        const uint8_t* hb = job_of[i] < 0 ? m.src->blob(l, experts[i] % NE) : m.stager->wait(job_of[i]);
        if (hb == nullptr) {
            err = "prefill: the expert source has no blob for a lent slot";
            ok = false;
            break;
        }
        if (const cudaError_t ce = cudaMemcpyAsync(dst, hb, bytes, cudaMemcpyHostToDevice, m.copy); ce != cudaSuccess) {
            err = std::string("prefill: refilling a lent slot: ") + cudaGetErrorString(ce);
            ok = false;
            break;
        }
        if (job_of[i] >= 0) m.stager->issued_one(job_of[i], m.copy);
    }
    m.stager->finish();
    if (const cudaError_t ce = cudaStreamSynchronize(m.copy); ce != cudaSuccess && ok) {
        err = std::string("prefill: refilling the lent slots: ") + cudaGetErrorString(ce);
        ok = false;
    }
    if (ok) cache.note_filled((int64_t) n);
    return ok;
}

}  // namespace basalt::prefill
