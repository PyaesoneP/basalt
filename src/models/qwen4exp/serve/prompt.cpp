// src/models/qwen4exp/serve/prompt.cpp - prompt operations for the persistent engine.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;
}  // namespace

int64_t QfnRuntime::loan_slots(int64_t chunk) { return serve_loans::lend_slots(xcache, g, ss, chunk); }

uint64_t QfnRuntime::loan_bytes(int32_t first) {
    return xcache.slot_offsets() ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[first])
                                 : (uint64_t) (xcache.slots() - first) *
                                       (uint64_t) basalt::kernels::cpu::expert_layout().max_blob;
}

bool QfnRuntime::loan_refill(std::string& e) {
    std::vector<int32_t> experts(loan.lent.size()), slots(loan.lent.size());
    for (size_t q = 0; q < loan.lent.size(); ++q) {
        experts[q] = loan.lent[q].first;
        slots[q] = loan.lent[q].second;
    }
    return sp.fill_slots(experts.data(), slots.data(), experts.size(), xcache, e);
}

void QfnRuntime::loan_close() {
    for (const auto& [i, slot] : loan.lent) host_res[(size_t) i] = slot;
    loan.lent.clear();
    loan.lent_chunk = 0;
}

// The batched path's slots are lent just before its first run and given back (refilled) before a window reads, so the
// windows always see the whole expert cache, or once the prompt is read.
bool QfnRequest::loan_back(std::string& e) {
    if (runtime_.loan.lent.empty()) return true;
    if (!ov_copied && (!runtime_.loan_refill(e) || !runtime_.xcache.sync_queued(e))) return false;
    runtime_.loan_close();
    ov_copied = false;
    return true;
}

bool QfnRequest::refill(std::string& e) {
    const bool out = !runtime_.loan.lent.empty();
    if (!loan_back(e)) return false;
    if (out) runtime_.res_upload();
    ov_copied = false;
    return true;
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow
bool QfnRequest::lend(int64_t tokens, std::string& e) {
    QfnRuntime::Loan& loan = runtime_.loan;
    basalt::core::ExpertCache& xcache = runtime_.xcache;
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false
    beside_ = runtime_.batch_on() && (tokens > runtime_.kReadAlone || resumed_chunk > 0);
    if (!runtime_.pf_borrow || runtime_.d_res == nullptr) return true;   // its own buffers: nothing to lend
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    basalt::prefill::Prefill::set_ring_depth(beside_ ? runtime_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    // what this segment needs, capped by the configured chunk: a request lends only what its own
    // prompt needs, so a large chunk costs a short prompt nothing
    // A bare `auto` reads a prompt in equal chunks of at most this many tokens: past a few thousand tokens
    // a chunk's cost per token stops falling (its experts stream once whatever its size) and then rises
    // with the chunk, so the rule is the fewest equal parts of at most this size, never a small tail.
    // `auto:N` and a fixed N keep the operator's number.  (Chunking changes the GEMM tiles and so the rounding of
    // a prompt's K/V; the answers can differ from another chunking by greedy near-ties.)
    int64_t cap = runtime_.read_cap();
    // Loan limits beside decoding slots: the loan stays within kLendCapDecoding slots (they keep their experts in
    // the cache) and takes only slots whose expert has a RAM copy (a lent slot is refilled from RAM, never read
    // from the file, while the slots decode).  A read that runs alone, on an idle engine or while the slots wait
    // for it, lends as an idle engine does and may refill lent slots from the file: a chunk cut to the RAM copies
    // (few when RAM is short or the KV has taken the cache's tail) would stream the experts again every few
    // hundred tokens, and the waiting slots would wait for all of it.  A loan under kBesideChunkFloor is not worth
    // sharing the card for: the part reads alone, below.
    int64_t loan_lim = std::numeric_limits<int64_t>::max();
    if (beside_) {
        loan_lim = runtime_.kLendCapDecoding;
        // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
        if (runtime_.src.ram().complement_ready())
            loan_lim = std::min<int64_t>(loan_lim, std::max<int64_t>(0, runtime_.src.ram().resident_lent_slots() -
                                                                         (xcache.full_slots() - xcache.slots())));
    }
    if (loan_lim != std::numeric_limits<int64_t>::max() && loan.first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = runtime_.loan_slots(runtime_.kBesideChunkFloor) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return runtime_.loan_slots(t) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            basalt::prefill::Prefill::set_ring_depth(kFullRing);
        }
    }
    auto [want, head_tok] = serve_loans::one_card_chunks(tokens, cap, !beside_, runtime_.o.prefill_auto_fit);
    // the chunk the read this continues had, if it fits
    const bool fixed_chunk = resumed_chunk > 0 && resumed_chunk <= cap;
    if (fixed_chunk) {
        want = resumed_chunk;
        head_tok = 0;
    }
    runtime_.sp.set_head_chunk(head_tok);
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    if (loan.first < 0) return true;
    const int ring_now = (int) basalt::prefill::Prefill::ring_slots_for(want);
    const int32_t first = std::max<int32_t>(loan.first, (int32_t) (xcache.slots() - runtime_.loan_slots(want)));
    std::vector<serve_loans::LentEntry> again;   // taken again: their slots hold no expert
    if (!loan.lent.empty()) {
        if (want <= loan.lent_chunk && runtime_.sp.ring_depth() == ring_now && !ov_copied &&
            (!fixed_chunk || want == runtime_.sp.chunk()))
            return true;   // the loan out covers this (a fixed chunk must be the layout's)
        // the slots the new loan takes again are not refilled first (their experts would be overwritten by the new
        // layout): only their table entries go back, and the loop that follows lends them again; the new loan's refill
        // brings their experts back after the prompt
        if (!ov_copied) {
            serve_loans::LoanSplit split = serve_loans::split_loan(loan.lent, first);
            for (const auto& [i, slot] : split.again) runtime_.host_res[(size_t) i] = slot;
            again = std::move(split.again);
            loan.lent = std::move(split.back);
        }
        if (!loan_back(e)) return false;
    }
    bool any = false;
    if (beside_) {
        if (runtime_.ba_job) { runtime_.ba_thr.join(); runtime_.ba_job = false; }   // no adaptive copy lands in a slot it moves
        if (!runtime_.xq_drain()) { e = "an adaptive refill failed"; return false; }
        if (!runtime_.move_routed_below(first, "prompt loan", e, &again)) return false;
        any = true;
    }
    if (want != runtime_.sp.chunk() || first != loan.first_now || runtime_.sp.ring_depth() != ring_now) {
        if (!runtime_.sp.relayout(want, xcache.device_slot(first), runtime_.loan_bytes(first), e)) return false;
        loan.first_now = first;
    }
    for (size_t i = 0; i < runtime_.host_res.size(); ++i)
        if (runtime_.host_res[i] >= first) {
            loan.lent.emplace_back((int32_t) i, runtime_.host_res[i]);
            runtime_.host_res[i] = basalt::core::kNotResident;
            any = true;
        }
    loan.lent_chunk = want;
    if (any) runtime_.res_upload();
    return true;
}

// `BYIELD <slot>` (the server: a shorter request is waiting): at the next chunk boundary the part read so
// far is copied into <slot> (this admission's own, or a free one the server reserved for a solo request),
// the request ends with `YIELDED <slot> <tokens>` + DONE cancel, and the server sends it again later: it
// continues from the slot with the same chunks.  Cooperative preemption, with a slot as the park.
// BYIELD: a read gives way at a chunk boundary after `q` tokens, into slot `ys`, when the rest is read the same
// way afterwards (more than a chunk and a short read left; beside decoding slots, `beside`, more than a short
// read: the rest is read beside them in the same chunk), text only, and the slot is not decoding
bool QfnRequest::can_yield(int64_t q, int64_t b0, int ys, bool beside) {
    return ys >= 0 && ys < (int) runtime_.bs.size() && !runtime_.bs[(size_t) ys].active &&
           n + (runtime_.admit_slot >= 0 ? runtime_.admit_max_new : (long long) max_new) + 8 <= runtime_.slot_cap[(size_t) ys] &&
           (runtime_.admit_slot < 0 || ys == runtime_.admit_slot) && runtime_.req_imgs.empty() && runtime_.o.prompt_cache > 0 &&
           (!in_slot || ys == slot_b) &&
           b0 - q > (beside ? runtime_.o.short_read : std::max<int64_t>(std::max<int64_t>(runtime_.sp.chunk(), 1), runtime_.o.short_read));
}

// the first `q` tokens of this read go to slot `ys`, which holds them until the request is sent again
// (`chunk`: the chunk of a read beside decoding slots, 0 for any other)
bool QfnRequest::park_read(int64_t q, int ys, std::string& ye, int64_t chunk) {
    std::vector<int32_t> pre(ids.begin(), ids.begin() + q);
    if (!runtime_.copy_to_slot(ys, pre, ye)) {
        runtime_.bs[(size_t) ys].cached = false;   // half written
        return false;
    }
    if (in_slot) {   // the read ran in this slot's own state: its PLE token window goes with it
        basalt::core::SessionState& t = *runtime_.bslot_ss[(size_t) ys];
        t.ple_prev[0] = (*rview).ple_prev[0];
        t.ple_prev[1] = (*rview).ple_prev[1];
        t.ple_token = (*rview).ple_token;
    }
    BSlot& sl = runtime_.bs[(size_t) ys];
    sl = BSlot{};
    sl.ids = std::move(pre);
    sl.cached = true;
    sl.partial = true;
    sl.partial_from0 = read_from == 0 || resumed_from0;
    sl.partial_chunk = chunk;
    sl.cvec = runtime_.cvec_cached;
    for (const ConvCheckpoint& c : runtime_.checks)   // the root / periodic checkpoints of this read
        if ((int64_t) c.ids.size() <= q &&
            basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), ids32.data()))
            sl.checks.push_back(c);
    yielded_at = q;
    yielded_slot = ys;
    return true;
}

int QfnRuntime::init_prompt() {
    if ((!no_spec && (o.spec < 2 || o.mtp.empty())) || o.prefill_chunk <= 0 ||
        (graph_hits && (thits.d_res == nullptr || host_res.empty()))) {
        basalt::log::error("basalt serve", "needs --spec T (0 for none; T >= 2 also needs the model's draft layer) "
                             "and --prefill CHUNK (and a fillable "
                             "--expert-cache; the graphed hit path additionally needs an expert profile)");
        return 2;
    }

    loan = Loan{};
    // a cache too small to lend the prompt path its buffers would make it allocate them on top, which over-subscribes a
    // card whose cache already filled its reserve, so the chunk is the largest one the cache can lend (a smaller chunk
    // only reads slower)
    if (pf_borrow && d_res != nullptr) {
        int64_t chunk = o.prefill_chunk;
        const int64_t slots = serve_loans::plan_lend(chunk, xcache, g, ss, o.prefill_auto, auto_ceiling, (int) auto_lend_pct);
        if (slots > 0) {
            if (o.prefill_auto)
                // the resolved ring: a chunk under stream_all_min() gets the staging slots and those for copies
                // ahead of its routing.  This is what `init` lays out, and what the INFO line reports to the Monitor tab.
                basalt::log::info("basalt serve", "prompt chunk auto: %lld tokens, a %lld-slot ring",
                             (long long) chunk,
                             (long long) basalt::prefill::Prefill::ring_slots_for(chunk));
            else if (chunk != o.prefill_chunk)
                basalt::log::info("basalt serve", "prompt chunk %lld -> %lld tokens so its buffers fit in "
                                     "the expert cache", (long long) o.prefill_chunk, (long long) chunk);
            o.prefill_chunk = chunk;
            loan.first = loan.first_now = (int32_t) (xcache.slots() - slots);
        } else if (o.prefill_auto) {
            o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
        }
    } else if (o.prefill_auto && d_res == nullptr) {
        o.prefill_chunk = 1024;   // no expert cache at all: small buffers of its own
    }
    if (loan.first >= 0) {
        basalt::log::info("basalt serve", "the prompt path borrows %lld VRAM cache slots (%.2f GiB)",
                     (long long) (xcache.slots() - loan.first), (double) loan_bytes(loan.first) / 1073741824.0);
    } else {
        basalt::log::info("basalt serve", "the prompt path allocates its own buffers (too few cache slots to borrow)");
        // First by arithmetic: a prompt path without a loan allocates its buffers, so the chunk must leave headroom
        // on the card (a chunk that fits to the last MiB leaves the GEMM library nothing: its GEMMs would then
        // fail to launch).  `bytes_needed` is the same count `init` makes.
        const int64_t kHeadroom = 512ll << 20;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const auto own_bytes = [&](int64_t c) { return (int64_t) basalt::prefill::Prefill::bytes_needed(g, ss, c); };
        const auto own_fits = [&](int64_t c) { return own_bytes(c) + kHeadroom <= (int64_t) free_b; };
        if (!own_fits(o.prefill_chunk))
            for (const int64_t c : kStepChunks)
                if (c < o.prefill_chunk && own_fits(c)) {
                    basalt::log::warn("basalt serve", "a %lld-token chunk's prompt buffers need %lld MiB, "
                                         "%lld MiB free: %lld-token chunks", (long long) o.prefill_chunk,
                                 (long long) (own_bytes(o.prefill_chunk) >> 20), (long long) (free_b >> 20), (long long) c);
                    o.prefill_chunk = c;
                    break;
                }
    }
    for (;;) {
        if (o.batch <= 0 && !o.no_pool) { sp.set_cpu_pool(&pool); sp.set_cpu_share(o.prefill_cpu_share); }   // the pool is idle while a prompt is read
        const bool lent = loan.first >= 0;
        if (sp.init(wt, g, ss, srcp, &xcache, host_res.data(), o.prefill_chunk, main_cs, err,
                    lent ? xcache.device_slot(loan.first) : nullptr, lent ? loan_bytes(loan.first) : 0))
            return 0;
        int64_t next = 0;
        for (const int64_t c : kStepChunks)
            if (c < o.prefill_chunk) { next = c; break; }
        if (err.find("do not fit") != std::string::npos && next > 0) {
            basalt::log::warn("basalt serve", "%s: trying a %lld-token chunk", err.c_str(), (long long) next);
            // start the prompt path over (a failed init may hold buffers), and consume the failed allocation's
            // error: it is sticky, and the next launch check would report "out of memory" for a kernel
            sp.reset();
            (void) cudaGetLastError();
            o.prefill_chunk = next;
            if (lent) loan.first = loan.first_now = (int32_t) (xcache.slots() - loan_slots(next));   // a smaller loan
            err.clear();
            continue;
        }
        basalt::log::error("basalt serve", "%s", err.c_str());
        if (err.find("fit") != std::string::npos)   // say what frees VRAM
            basalt::log::error("basalt serve", "the GPU has too little free VRAM for the prompt path: move images "
                                 "to the CPU (--vision cpu) or off, close other programs using the GPU, use a shorter "
                                 "context, or read prompts in smaller chunks (--prefill 512)");
        return 1;
    }
}

}  // namespace basalt::models::qwen4exp::serve
