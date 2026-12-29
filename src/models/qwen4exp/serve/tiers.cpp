// src/models/qwen4exp/serve/tiers.cpp - tiers operations for the persistent engine.
#include "basalt/core/file_expert_source.hpp"
#include "basalt/core/expert_tier_plans.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"

#include <numeric>

namespace basalt::models::qwen4exp::serve {

namespace {
bool sync_event(cudaEvent_t ev, const char* what) {
    const cudaError_t e = cudaEventSynchronize(ev);
    if (e != cudaSuccess) {
        basalt::log::error("basalt serve", "%s: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}
}  // namespace

// The resident RAM copy keeps the experts the profile ranks hottest, but which experts a conversation routes differs
// from one conversation to the next and stays steady within one.  So before each request the experts the last ones
// routed most, whole in the application cache, replace the coldest of the copy: a copy in RAM, no read, at most
// kRerankBytes per request.
void QfnRuntime::rerank_ram() {
    constexpr uint64_t kRerankBytes = 1ull << 30;
    if (!src.ram().complement_ready() || !src.app_cache_on()) return;
    std::vector<float>& counts = drive.d.ram_heat;
    const int64_t L = g.n_layers, E = g.n_expert;
    if (counts.size() != (size_t) (L * E)) {   // the first request: counting starts with its decode
        counts.assign((size_t) (L * E), 0.0f);
        return;
    }
    const auto t0 = Clock::now();
    const std::vector<basalt::core::detail::RerankMove> moves = basalt::core::detail::choose_rerank_moves(
        counts, L, E, [&](int64_t l, int64_t e) { return src.ram().has_resident(l, e); },
        [&](int64_t l, int64_t e) { return src.in_ram(l, e); });
    uint64_t moved = 0;
    int64_t n = 0;
    for (const basalt::core::detail::RerankMove& m : moves) {
        if (moved >= kRerankBytes) break;
        const uint64_t b = src.rerank_swap(m.layer, m.in, m.out);
        moved += b;
        n += b > 0;
    }
    // --expert-profile-save without the adaptive tier learns from these counts: each adds up to twice itself over its
    // halvings, so the sum is proportional to the routing (as with the adaptive rounds' decayed counts)
    if (!heat.empty() && drive.d.usage.empty())
        for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) counts[i];
    for (float& c : counts) c *= 0.5f;
    if (n > 0)
        basalt::log::info("basalt serve", "RAM tier: %lld experts moved in from the application cache (%.2f GiB, %.0f ms)",
                          (long long) n, (double) moved / 1073741824.0,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

// Seeds the adaptive tier's usage counts from the routing of the prompt just read, so the first adaptation rounds
// of a request already move the experts the new topic uses toward the GPU.  The earlier usage decays to kSeedKeep and
// the prompt adds its routed-entry counts scaled to kSeedTokens tokens of usage.  Resident experts are always seeded;
// of the rest only the kSeedTop with the most prompt entries are.
void seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                            const std::vector<int32_t>& host_res) {
    constexpr double kSeedTokens = 64.0;
    constexpr float kSeedKeep = 0.3f;
    constexpr size_t kSeedTop = 32;
    if (tokens <= 0 || usage.empty() || hist.size() != usage.size() || host_res.size() != usage.size()) return;
    std::vector<uint8_t> allow(hist.size(), 1);
    std::vector<std::pair<float, size_t>> rank;
    for (size_t i = 0; i < hist.size(); ++i) {
        if (hist[i] == 0 || host_res[i] >= 0) continue;
        allow[i] = 0;
        rank.emplace_back((float) hist[i], i);
    }
    const size_t k = std::min(rank.size(), kSeedTop);
    std::partial_sort(rank.begin(), rank.begin() + (ptrdiff_t) k, rank.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t j = 0; j < k; ++j) allow[rank[j].second] = 1;
    const float scale = (float) (kSeedTokens / (double) tokens);
    for (size_t i = 0; i < hist.size(); ++i) usage[i] = usage[i] * kSeedKeep + (allow[i] ? scale * (float) hist[i] : 0.0f);
}

void QfnRuntime::res_upload() {
    if (d_res != nullptr) res_put(d_res);
}

void QfnRuntime::rank_swaps(std::vector<Swap>& swaps, bool across) {
    swaps.clear();
    if (across) {
        // one ranking over every layer: a layer that routes more experts than its slots hold takes the slots of
        // the least-routed experts of any layer, so the slots follow the request's layers; with every layer's
        // residents to choose from, a missing expert is a candidate at a lower count.
        struct Ent { float u; int32_t rank, layer, e; };
        std::vector<Ent> cand, vict;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const float* u = drive.d.usage.data() + l * g.n_expert;
            const int32_t* r = host_res.data() + l * g.n_expert;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                const int32_t rk = prof_rank[(size_t) (l * g.n_expert + e)];
                if (r[e] >= 0) vict.push_back({u[e], rk, (int32_t) l, e});
                else if (u[e] >= 1.5f) cand.push_back({u[e], rk, (int32_t) l, e});
            }
        }
        if (cand.empty() || vict.empty()) return;
        auto key = [](const Ent& x) { return std::make_tuple(x.rank, x.layer, x.e); };
        std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u > b.u : key(a) < key(b);
        });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u < b.u : key(a) > key(b);
        });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].u < vict[i].u + 1.5f) break;
            swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
        }
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        return;
    }
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            if (r[e] >= 0) vict.emplace_back(u[e], e);
            else if (u[e] >= 2.0f) cand.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

// Up to `room` more swaps over every layer: CPU-tier experts routed about once lately (a count from once_bar up to the
// main ranking's floor), each against a resident expert at least once_bar below it that no swap of the round takes
void QfnRuntime::rank_once(std::vector<Swap>& swaps, size_t room) {
    struct Ent { float u; int32_t rank, layer, e; };
    std::vector<Ent> cand, vict;
    std::vector<uint8_t> taken(host_res.size(), 0);
    for (const Swap& s : swaps) taken[(size_t) s.lout * g.n_expert + s.out] = 1;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            if (r[e] >= 0) {
                if (!taken[i] && u[e] < 1.5f - once_bar) vict.push_back({u[e], prof_rank[i], (int32_t) l, e});
            } else if (u[e] >= once_bar && u[e] < 1.5f) {
                cand.push_back({u[e], prof_rank[i], (int32_t) l, e});
            }
        }
    }
    const size_t nc = std::min(room, std::min(cand.size(), vict.size()));
    if (nc == 0) return;
    auto key = [](const Ent& x) { return std::make_tuple(x.rank, x.layer, x.e); };
    std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u > b.u : key(a) < key(b);
    });
    std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [&](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u < b.u : key(a) > key(b);
    });
    for (size_t i = 0; i < nc; ++i) {
        if (cand[i].u < vict[i].u + once_bar) break;
        swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
    }
}

void QfnRuntime::xq_settle() {
    if (!xq_unsettled) return;
    (void) sync_event(adapt_ev, "adaptive settle sync");
    for (const auto& [l, e] : xq_spare_released) src.ram().spare_release(l, e);
    xq_spare_released.clear();
    for (const auto& [l, e] : xq_released) srcp->release(l, e);
    xq_released.clear();
    res_upload();
    xq_unsettled = false;
}

// `ranked`: the round's ranking already made (rank_swaps reads nothing xq_settle changes)
bool QfnRuntime::xq_round(std::vector<Swap>* ranked) {
    xq_settle();
    std::vector<Swap> swaps;
    if (ranked != nullptr) swaps.swap(*ranked);
    else rank_swaps(swaps, xq_across);
    const size_t n_ranked = swaps.size();
    // a saturated pipeline takes more than the base share
    const size_t base = (size_t) o.adapt_swaps;
    const size_t cap = xq_saturated ? base * (size_t) kSatBoost : base;
    xq_saturated = n_ranked >= base * (size_t) kSatRatio;
    if (swaps.size() > cap) swaps.resize(cap);
    // a round with base share to spare spends it on experts routed about once lately
    if (xq_across && swaps.size() < base) rank_once(swaps, std::min(base - swaps.size(), kOnceSwaps));
    xq.clear();
    size_t n_noplace = 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    auto plan = [&](const Swap& s) -> bool {
        const int32_t slot = host_res[(size_t) s.lout * g.n_expert + s.out];
        if (slot < 0) return true;
        const bool xchg = src.ram().complement_ready() && src.ram().has_resident(s.layer, s.in) &&
                          !src.ram().has_resident(s.lout, s.out);
        uint64_t off = 0;
        if (xchg) {
            uint8_t* dst = src.ram().spare_take(s.lout, off);
            if (dst == nullptr) { ++n_noplace; return true; }   // no free place: a later round
            if (cudaMemcpyAsync(dst, xcache.device_slot(slot), (size_t) lay.blob_bytes(s.lout),
                                cudaMemcpyDeviceToHost, adapt_stream) != cudaSuccess) {
                basalt::log::error("basalt serve", "an eviction copy failed (layer %d, slot %d): %s",
                             (int) s.lout, (int) slot, cudaGetErrorString(cudaGetLastError()));
                (void) cudaStreamSynchronize(adapt_stream);
                src.ram().spare_return(s.lout, off);
                return false;
            }
        }
        xq.push_back({s.layer, s.in, s.out, s.lout, slot, off, xchg});
        return true;
    };
    auto rollback_xq = [&]() {
        if (xq.empty()) return;
        (void) cudaStreamSynchronize(adapt_stream);
        for (const XSwap& x : xq)
            if (x.xchg) src.ram().spare_return(x.lout, x.off);
        xq.clear();
    };
    for (const Swap& s : swaps)
        if (!plan(s)) { rollback_xq(); return false; }
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    xq_swapped += (int64_t) xq.size();
    xq_noplace += (int64_t) n_noplace;
    if (!xq.empty()) {
        cudaEventRecord(adapt_ev, adapt_stream);
        xq_stage = 1;
    }
    for (float& v : drive.d.usage) v *= fast_decay;
    return true;
}

// `wait`: step (3) waits for the copies even with the landed words (the batch windows, a drain)
bool QfnRuntime::xq_advance(bool wait) {
    if (xq_stage == 0) return true;
    if (xq_stage == 2) ver.flush_post_launch();
    const bool nowait = xq_stage == 2 && xq_words && !wait && !xq_word_failed;
    if (!nowait && !sync_event(adapt_ev, "adaptive advance sync")) return false;
    if (xq_stage == 1) {
        for (size_t i = 0; i < xq.size(); ++i) {
            const XSwap& x = xq[i];
            if (x.xchg && !src.ram().spare_land(x.lout, x.out, x.off)) {
                basalt::log::error("basalt serve", "an evicted expert has no RAM place (layer %d, expert %d)",
                             (int) x.lout, (int) x.out);
                for (size_t j = i; j < xq.size(); ++j)
                    if (xq[j].xchg) src.ram().spare_return(xq[j].lout, xq[j].off);
                res_upload();
                xq.clear();
                xq_stage = 0;
                return false;
            }
            host_res[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        {   // the residency uploads go ahead of the incoming copies in the copy queue
            std::string perr;
            if (!ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
            res_upload();
            ver.dm_fence(adapt_stream);
        }
        const uint32_t* pw = nullptr;   // this round's landed words and number
        xq_words = xq_pin != nullptr && ver.landed_ok();
        if (xq_words) {
            ++xq_no;
            uint32_t* w = xq_pin + (size_t) (xq_no % kXqPinRounds) * (size_t) (g.n_layers + 1);
            // a layer without an incoming copy is in now, the others once their own copies are
            for (int64_t l = 0; l < g.n_layers; ++l) w[l] = xq_no;
            for (const XSwap& x : xq) w[x.layer] = xq_no - 1;
            w[g.n_layers] = xq_no;
            if (cudaMemcpyAsync(ver.landed_words(), w, (size_t) g.n_layers * 4, cudaMemcpyHostToDevice, adapt_stream) !=
                cudaSuccess) {
                basalt::log::error("basalt serve", "the landed words' copy failed: %s", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            pw = w;
        }
        xq_copy_ok.assign(xq.size(), 1);
        xq_word_failed = false;
        if (!xq.empty()) {   // the copies are queued once the next window is launched, and run beside it
            auto copies = [this, pw] {
                const auto& lay2 = basalt::kernels::cpu::expert_layout();
                std::vector<uint32_t> ord(xq.size());   // layer order: a layer's word goes up right after its own copies
                std::iota(ord.begin(), ord.end(), 0u);
                std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return xq[a].layer < xq[b].layer; });
                for (size_t k = 0; k < ord.size(); ++k) {
                    const uint32_t idx = ord[k];
                    const XSwap& x = xq[idx];
                    const uint8_t* b = srcp->blob(x.layer, x.in);
                    if (b == nullptr || cudaMemcpyAsync(xcache.device_slot(x.slot), b, (size_t) lay2.blob_bytes(x.layer),
                                                        cudaMemcpyHostToDevice, adapt_stream) != cudaSuccess) {
                        xq_copy_ok[idx] = 0;
                        basalt::log::warn("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                                     (int) x.layer, (int) x.slot, cudaGetErrorString(cudaGetLastError()));
                    }
                    if (pw != nullptr && (k + 1 == ord.size() || xq[ord[k + 1]].layer != x.layer) &&
                        cudaMemcpyAsync(ver.landed_words() + x.layer, pw + g.n_layers, 4, cudaMemcpyHostToDevice,
                                        adapt_stream) != cudaSuccess) {
                        xq_word_failed = true;
                        basalt::log::warn("basalt serve", "the landed word's copy failed (layer %d): %s", (int) x.layer,
                                     cudaGetErrorString(cudaGetLastError()));
                    }
                }
                cudaEventRecord(adapt_ev, adapt_stream);
                (void) cudaStreamQuery(adapt_stream);
            };
            // a copy from pageable RAM holds the calling thread until the copy runs, and a window launched ahead of it
            // waits for that thread to serve its rings: such a round's copies are queued here, before the window
            if (std::all_of(xq.begin(), xq.end(), [&](const XSwap& x) { return srcp->pinned(x.layer, x.in); }))
                ver.set_post_launch(std::move(copies));
            else
                copies();
        } else {
            cudaEventRecord(adapt_ev, adapt_stream);
            (void) cudaStreamQuery(adapt_stream);
        }
        xq_stage = 2;
        return true;
    }
    // with the landed words the incoming experts are resident from the next window on while their copies land:
    // its gate/up launches wait for them, and what needs them done waits in xq_settle
    for (size_t i = 0; i < xq.size(); ++i) {
        const XSwap& x = xq[i];
        const bool ok = i >= xq_copy_ok.size() || xq_copy_ok[i] != 0;
        if (!ok) continue;
        host_res[(size_t) x.layer * g.n_expert + x.in] = x.slot;
        if (x.xchg) {
            if (nowait) xq_spare_released.emplace_back(x.layer, x.in);
            else src.ram().spare_release(x.layer, x.in);
        }
        if (nowait) xq_released.emplace_back(x.layer, x.in);
        else srcp->release(x.layer, x.in);
    }
    if (nowait) {
        std::string perr;
        if (!ver.landed_need(xq_no, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            return false;
        }
        xq_unsettled = true;
    } else {
        res_upload();
    }
    xq.clear();
    xq_copy_ok.clear();
    xq_word_failed = false;
    xq_stage = 0;
    return true;
}

bool QfnRuntime::xq_drain() {
    while (xq_stage != 0)
        if (!xq_advance(true)) return false;
    xq_settle();
    return true;
}

int QfnRuntime::init_tiers() {
    all_experts_resident = !host_res.empty() &&
        std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });
    if (o.adapt_every > 0 && o.adapt_swaps > 0 && !all_experts_resident)
        drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);

    if (!o.expert_profile_save.empty() && !all_experts_resident) {
        // the routing comes from the adaptive tier's rounds, or else from the RAM tier's re-rank (rerank_ram)
        if (host_res.empty() || (drive.d.usage.empty() && !(src.ram().complement_ready() && src.app_cache_on())))
            basalt::log::warn("basalt serve", "--expert-profile-save needs an expert profile and the adaptive tier "
                                 "(--adapt-every and --adapt-swaps above 0) or the resident RAM copy with the "
                                 "application cache: nothing will be saved");
        else
            heat.assign((size_t) (g.n_layers * g.n_expert), 0.0);
    }
    profile_saved_at = Clock::now();
    adapt_stream = nullptr;
    if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill stream");
        return 1;
    }

    adapt_ev = nullptr;
    if (cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill event");
        return 1;
    }

    // the profile's rank of each pair: of equally routed experts the better-ranked one comes in and the worse-ranked
    // one leaves first
    prof_rank = std::vector<int32_t>((size_t) (g.n_layers * g.n_expert), (int32_t) profile.size());
    for (size_t i = 0; i < profile.size(); ++i) {
        const int64_t pl = profile[i].first, pe = profile[i].second;
        if (pl >= 0 && pl < g.n_layers && pe >= 0 && pe < g.n_expert && prof_rank[(size_t) (pl * g.n_expert + pe)] == (int32_t) profile.size())
            prof_rank[(size_t) (pl * g.n_expert + pe)] = (int32_t) i;
    }

    // The resident RAM mode: a round's swaps move in three steps at window
    // boundaries, with no host copy and no blocking copy on the decode path.  (1) The evicted experts' slots are
    // copied by DMA into free places of the RAM copy (they stay resident meanwhile).  (2) Those places become
    // theirs, the CPU computes them, and the incoming experts are copied into the slots.  (3) The incoming experts
    // are resident and their RAM places free.  Step (2) waits for the eviction copies; at step (3) the next
    // window's gate/up launches wait for their own layer's incoming copies (the landed words below), so the loop
    // does not, and where an expert runs depends only on the window count, as with the plain rounds.
    // Its rounds come every --adapt-every windows, so the counts decay less per round than the plain default
    // (--adapt-decay when given, else 0.85): the routing counts stay large enough for the thresholds.
    fast_decay = o.adapt_decay_set ? o.adapt_decay : 0.85f;   // PROBE adapt sets it

    // the rounds rank over all layers when every layer's
    // blobs are one size (a slot then takes any layer's expert)
    xq_across = true;
    for (int64_t l = 1; xq_across && l < g.n_layers; ++l)
        xq_across = basalt::kernels::cpu::expert_layout().blob_bytes(l) == basalt::kernels::cpu::expert_layout().blob_bytes(0);

    xq_stage = 0;   // 0 idle, 1 evictions copying to RAM, 2 incoming experts copying to their slots
    xq_saturated = false;   // the last round had at least kSatRatio times --adapt-swaps misses to swap
    xq_swapped = 0;
    xq_noplace = 0;

    xq_no = 0;
    xq_words = false;   // the round in flight writes the landed words
    xq_pin = nullptr;
    if (ver.landed_words() != nullptr &&
        cudaHostAlloc((void**) &xq_pin, (size_t) kXqPinRounds * (size_t) (g.n_layers + 1) * 4, cudaHostAllocPortable) !=
            cudaSuccess) {
        cudaGetLastError();
        xq_pin = nullptr;
    }
    // a round made resident before its copies were done: the bookkeeping that waits for them (the next round or
    // a drain), and the RAM pages of its experts
    xq_unsettled = false;
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
