// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/expert_readers.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <deque>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer));
    return true;
}

bool ExpertSource::layer_blobs_start(int64_t layer, const int32_t* experts, int n, const uint8_t** out, bool* pending) {
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        ok &= (out[i] = blob(layer, experts[i])) != nullptr;
        pending[i] = false;
    }
    return ok;
}

bool plan_cache_slots(LoadPlan& plan, ExpertSource& src, ExpertCache& cache, int device, const std::pair<int32_t, int32_t>* pairs,
                      const int32_t* slots, int64_t n, std::string& err) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    for (int64_t i = 0; i < n; ++i) {
        const auto [layer, expert] = pairs[i];
        uint8_t* dst = cache.device_slot(slots[i]);
        if (dst == nullptr) {
            err = "ExpertCache::fill_slot: slot " + std::to_string(slots[i]) + " is outside the arena";
            return false;
        }
        FilePiece pc[3];
        if (const int np = src.file_pieces(layer, expert, pc); np > 0) {   // EXL3: each role is read into its place
            for (int p = 0; p < np; ++p) {
                LoadItem part;
                part.bytes = pc[p].bytes;
                part.file = plan.file_fd(pc[p].fd);
                part.off = pc[p].offset;
                part.dev = dst + pc[p].dst;
                part.device = device;
                plan.add(part);
            }
            continue;
        }
        LoadItem it;
        it.bytes = lay.blob_bytes(layer);
        it.dev = dst;
        it.device = device;
        int fd = -1;
        uint64_t off = 0;
        if (src.file_extent(layer, expert, fd, off)) {
            it.file = plan.file_fd(fd);
            it.off = off;
        } else {   // held in RAM already: copied to the card, counted where it was read
            it.from = src.blob(layer, expert);
            it.count = 0;
            if (it.from == nullptr) {
                err = "expert blob " + std::to_string(layer) + "/" + std::to_string(expert) + " is not readable";
                return false;
            }
        }
        plan.add(it);
    }
    cache.note_filled(n);
    return true;
}

}  // namespace basalt::core
