#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

float* Prefill::hand_buffer(int b) const { return b == 0 || b == 1 ? impl_->hand[b] : nullptr; }

int64_t Prefill::hand_rows() const { return impl_->hand[0] != nullptr && impl_->hand[1] != nullptr ? impl_->hand_rows : 0; }

bool Prefill::reserve_hand_off(int64_t rows, std::string& err) {
    Impl& m = *impl_;
    if (m.hand[0] != nullptr && m.hand[1] != nullptr && m.hand_rows >= rows) return true;
    for (int b = 0; b < 2; ++b) {
        if (m.hand[b] != nullptr) cudaFreeHost(m.hand[b]);
        m.hand[b] = nullptr;
    }
    m.hand_rows = 0;
    for (int b = 0; b < 2; ++b)
        if (core::host_alloc((void**) &m.hand[b], (size_t) rows * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    m.hand_rows = rows;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

void Prefill::set_layer_major(int64_t tokens) { g_layer_major_tokens = std::max<int64_t>(0, tokens); }
int64_t Prefill::layer_major() { return g_layer_major_tokens; }

// A layer-major read applies to a prompt of several streamed chunks read by this card alone, every layer here.
bool Prefill::layer_major_fits(int64_t n) const {
    const Impl& m = *impl_;
    return g_layer_major_tokens > 0 && m.g != nullptr && m.src != nullptr && n > m.T && m.T >= stream_all_min() &&
           m.ring >= RING_MAX && stage_lb_ == 0 && stage_le_ == m.g->n_layers && next_ == nullptr &&
           hand_in_ == nullptr && !rows_in_place_ && !keep_last_ && !m.pp && m.ring_peer == nullptr &&
           m.remote_res == nullptr;
}

std::vector<Prefill::Group> Prefill::layer_major_groups(int64_t n, int64_t chunk, int64_t head, int64_t group) {
    std::vector<Group> out;
    if (n <= 0 || chunk <= 0) return out;
    const int64_t first = head > 0 && n > chunk ? std::min(head, chunk) : chunk;
    for (int64_t a = 0, at = 0; a < n;) {
        Group gr{a, a, 0};
        while (gr.b < n) {
            const int64_t len = std::min(at == 0 ? first : chunk, n - gr.b);
            if (gr.b > a && gr.b + len - a > group) break;
            gr.b += len;
            gr.last = len;
            ++at;
        }
        out.push_back(gr);
        a = gr.b;
    }
    return out;
}

// Groups of the chunks the chunk-by-chunk read would cut (the head chunk, then chunk() each), each read layer by layer:
// a pass is the stage [l, l + 1) over the group's chunks, its rows coming from and going to `lm_rows`.  The GDN and
// QSA state of a layer advances chunk after chunk as before; only the order of the layers and chunks changes.
bool Prefill::run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Impl& m = *impl_;
    const int64_t L = m.g->n_layers, T = m.T;
    const int64_t want = std::max(T, g_layer_major_tokens);
    const std::vector<Group> groups = layer_major_groups(n, T, head_chunk_, want);
    int64_t widest = 0;
    for (const Group& gr : groups) widest = std::max(widest, gr.b - gr.a);
    // the rows live in the expert source's lendable cache segment when it has one (cache places between prompts; a
    // prompt borrows only the rows of its widest group, the rest keeps its experts), else in RAM of their own, kept
    // for the next long prompt
    float* rows = (float*) m.src->lend((uint64_t) widest * D * 4);
    struct GiveBack {
        core::ExpertSource* src;
        ~GiveBack() {
            if (src == nullptr) return;
            (void) cudaDeviceSynchronize();   // no copy of the rows is still in flight when they become cache places
            src->return_lent();
        }
    } give_back{rows != nullptr ? m.src : nullptr};
    if (rows == nullptr && m.lm_rows_cap < want) {
        if (m.lm_rows != nullptr) cudaFreeHost(m.lm_rows);
        m.lm_rows = nullptr;
        m.lm_rows_cap = 0;
        if (core::host_alloc((void**) &m.lm_rows, (size_t) want * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            m.lm_rows = nullptr;
            basalt::log::warn("basalt prefill", "layer-major read: %.2f GiB of pinned RAM for the rows is not there; "
                              "this prompt is read chunk by chunk", (double) want * D * 4 / 1073741824.0);
            return run_impl(tokens, n, pos0, err);
        }
        m.lm_rows_cap = want;
    }
    if (rows == nullptr) rows = m.lm_rows;
    // the hooks a pass must not run, and the stage it borrows; put back however the read ends
    struct Restore {
        Prefill& p;
        decltype(Prefill::on_chunk) chunk;
        decltype(Prefill::on_layer) layer;
        decltype(Prefill::should_stop) stop;
        int64_t head, lb, le;
        bool single;
        ~Restore() {
            p.on_chunk = std::move(chunk);
            p.on_layer = std::move(layer);
            p.should_stop = std::move(stop);
            p.head_chunk_ = head;
            p.stage_lb_ = lb;
            p.stage_le_ = le;
            p.single_chunk_ = single;
            p.hand_in_ = nullptr;
            p.lm_out_ = nullptr;
        }
    } restore{*this, std::move(on_chunk), std::move(on_layer), std::move(should_stop), head_chunk_, stage_lb_, stage_le_,
              single_chunk_};
    on_chunk = nullptr;
    on_layer = nullptr;
    should_stop = nullptr;
    m.forget_slots();
    const int64_t tokens0 = stats_.tokens, chunks0 = stats_.chunks;
    int64_t chunks = 0;
    for (const Group& gr : groups) chunks += (gr.b - gr.a - gr.last + T - 1) / T + 1;
    basalt::log::info("basalt prefill", "a %lld-token prompt read layer by layer in %zu groups of up to %lld tokens",
                      (long long) n, groups.size(), (long long) want);
    for (const Group& gr : groups) {
        const int64_t a = gr.a, b = gr.b, last = gr.last;
        if (restore.stop && restore.stop()) { err = "cancelled"; return false; }
        const int32_t ple0[2] = {m.ss->ple_prev[0], m.ss->ple_prev[1]};
        for (int64_t l = 0; l < L; ++l) {
            if (restore.layer) restore.layer(l, L, b - a, pos0 + a);
            stage_lb_ = l;
            stage_le_ = l + 1;
            hand_in_ = l == 0 ? nullptr : rows;
            lm_out_ = rows;
            single_chunk_ = b - a <= T;
            m.ss->ple_prev[0] = ple0[0];
            m.ss->ple_prev[1] = ple0[1];
            if (!run_impl(tokens + a, b - a, pos0 + a, err)) return false;
        }
        head_chunk_ = 0;   // only the prompt's first chunk is the short one
        // every layer stands at the group's end: the group is reported with its last chunk's final rows (its rows went
        // to on_chunk_rows already when that is set)
        const auto& at_end = on_chunk_rows ? on_chunk_report : restore.chunk;
        if (at_end) {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (!at_end(m.R, last, pos0 + b - last, err)) return false;
        }
    }
    stats_.tokens = tokens0 + n;
    stats_.chunks = chunks0 + chunks;
    return true;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    if (impl_) impl_->forget_slots();   // the lent slots were refilled with experts since the last prompt
    const bool lm = layer_major_fits(n);
    if (!lm && g_layer_major_tokens > 0 && impl_->g != nullptr && n > impl_->T && impl_->T < stream_all_min())
        basalt::log::info("basalt prefill", "a %lld-token prompt read chunk by chunk: its %lld-token chunks are below "
                          "the %lld a layer-major read streams", (long long) n, (long long) impl_->T,
                          (long long) stream_all_min());
    const bool body_ok = lm ? run_layer_major(tokens, n, pos0, err) : run_impl(tokens, n, pos0, err);
    // the tokens the warm-up reads belong to this request: wait for it once the run that reads them is over
    impl_->warm.pending = false;
    const bool stop_warm = !body_ok || (should_stop && should_stop());
    if (impl_->warm.fut.valid() && (stop_warm || pos0 + n >= impl_->warm.to)) {
        if (stop_warm) impl_->warm.stop.store(true, std::memory_order_release);
        impl_->warm.fut.wait();
    }

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    return true;
}

}  // namespace basalt::prefill
