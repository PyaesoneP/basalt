#include "common.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/platform/compiler.hpp"
#include <atomic>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// The device-planned tail's window start: the residency table and the release word.
bool Verifier::dm_begin(std::string& err, DecodeGaps* gm) {
    if (!dm_sync(err)) return false;
    decode_events().stamp(4);
    if (gm) gm->mark(13);
    *(volatile uint32_t*) dm_->h_stop = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

}  // namespace basalt::core
