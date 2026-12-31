// src/models/qwen4exp/serve/slots.cpp - slots operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
bool sync_device(const char* what, std::string& e) {
    const cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) {
        e = std::string(what) + ": " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}
}  // namespace

// a view of the solo session carrying slot b's state: what the request path and the solo verifier work on for a
// request that runs in that slot
void QfnRuntime::make_view(basalt::core::SessionState& v, int b) {
    const basalt::core::SessionState& t = *bslot_ss[(size_t) b];
    v = ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// the session a request just left behind (its prompt) -> slot b's session
bool QfnRuntime::copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) {
    const int64_t upto = (int64_t) ids.size();
    basalt::core::SessionState& from = *rsp;
    basalt::core::SessionState& to = *bslot_ss[(size_t) b];
    if (from.gdn_state != to.gdn_state) {   // else the same state (slot 0, or the request's own slot)
        // the elastic KV: the slot backs the copied cells and its room past them, and gives back the rest
        if (!kv_fit(to, upto + kKvGrowCells, e) || !kv_release(to, upto + kKvGrowCells, e)) return false;
        if (!sync_device("batch admission: device sync failed", e)) return false;
        basalt::core::ConversationCheckpoint ck;
        ck.ids = ids;
        if (!basalt::core::conversation_checkpoint_save(ck, from, g, e) ||
            !basalt::core::conversation_checkpoint_restore(ck, to, g, e))
            return false;
        for (int64_t j = 0; j < from.n_qsa; ++j)
            if (!basalt::core::conversation_kv_copy(from.qsa_states[j],
                                                    to.qsa_states[j], g, upto, true, e))
                return false;
        if (!sync_device("batch admission: device sync failed", e)) return false;
    }
    if (batch_spec && !mtp.copy_store(mtp.main_store(), b, upto, e)) return false;   // the draft layer's K/V
    return true;
}

bool QfnRuntime::hold_slot(int b, const ConvCheckpoint* at, std::string& e) {
    slot_held = SlotHeld{};
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    basalt::core::SessionState& from = *bslot_ss[(size_t) b];
    if (from.gdn_state != rsp->gdn_state) {
        if (!sync_device("batch slot hold: device sync failed", e)) return false;
        if (at == nullptr) {
            slot_held.ck.ids = bs[(size_t) b].ids;
            if (!basalt::core::conversation_checkpoint_save(slot_held.ck, from, g, e)) return false;
        }
        for (int64_t j = 0; j < from.n_qsa; ++j) {
            if (!basalt::core::conversation_kv_save(slot_held.kv.emplace_back(), from.qsa_states[j], g,
                                                    upto, true, e) ||
                !sync_device("batch slot hold: device sync failed", e))
                return false;
        }
    }
    slot_held.b = b;
    return true;
}

// slot b's session -> the request's (the reverse of copy_to_slot): a request that continues the conversation an idle
// slot holds reads on from there.
// `at`: one of the slot's checkpoints - only the K/V up to it is copied and its state restored instead
bool QfnRuntime::copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) {
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    const bool held = slot_held.b == b;
    basalt::core::SessionState& from = *bslot_ss[(size_t) b];
    basalt::core::SessionState& to = *rsp;
    if (from.gdn_state != to.gdn_state) {   // else the same state (slot 0, or the request's own slot)
        if (!sync_device("batch slot restore: device sync failed", e)) return false;
        if (at != nullptr || held) {
            if (!basalt::core::conversation_checkpoint_restore(at != nullptr ? *at : slot_held.ck, to, g, e)) return false;
        } else {
            basalt::core::ConversationCheckpoint ck;
            ck.ids = bs[(size_t) b].ids;
            if (!basalt::core::conversation_checkpoint_save(ck, from, g, e) ||
                !basalt::core::conversation_checkpoint_restore(ck, to, g, e))
                return false;
        }
        for (int64_t j = 0; j < from.n_qsa; ++j) {
            // the slot's cells straight into the request's session (a held slot's from its RAM copy)
            if (held ? !basalt::core::conversation_kv_restore(slot_held.kv[(size_t) j], to.qsa_states[j],
                                                              g, upto, true, e)
                     : !basalt::core::conversation_kv_copy(from.qsa_states[j],
                                                           to.qsa_states[j], g, upto, true, e))
                return false;
        }
        if (!sync_device("batch slot restore: device sync failed", e)) return false;
    }
    if (held) slot_held = SlotHeld{};
    if (batch_spec && !mtp.copy_store(b, mtp.main_store(), upto, e)) return false;
    return true;
}

// the solo conversation's draft K/V from slot 0's store back into the main sequence once a request in another slot
// has drafted there; `keep` false: the solo session gave its cells to that request, nothing comes back
void QfnRuntime::solo_draft_back(bool keep) {
    if (!solo_draft_in0) return;
    solo_draft_in0 = false;
    std::string e;
    if (keep && live_ok && !live.empty() && !mtp.copy_store(0, mtp.main_store(), (int64_t) live.size(), e))
        basalt::log::warn("basalt serve", "the solo conversation's draft K/V: %s", e.c_str());
}

}  // namespace basalt::models::qwen4exp::serve
