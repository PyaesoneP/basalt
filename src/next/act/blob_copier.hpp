// src/next/act/blob_copier.hpp - expert blobs from wherever the source has them into the card's memory.
//
// The card copies what page-locked RAM holds from there. Reader threads bring the others into page-locked buffers ahead of
// their copies (prefill::Stager): from the drive around the OS's file cache, or from RAM when the application cache or at
// least half of the file cache's pages have them. The RAM tier moves nothing while a list is copied.
//
// Threads: the stager's readers. One thread at a time calls a copier; the one that computes experts on the CPU calls start(),
// for a slot of the application cache may be one it still reads into.
#pragma once

#include "basalt/core/file_expert_source.hpp"
#include "basalt/prefill/stager.hpp"

#include <cstdint>
#include <vector>

namespace basalt::next {

struct Blob {
    int32_t layer = 0, expert = 0;
};

class BlobCopier {
public:
    /// `layer_bytes`: [layer] a blob's; `depth`: blobs read ahead of their copies at most.
    BlobCopier(core::FileExpertSource& src, std::vector<uint64_t> layer_bytes, int depth);

    /// Starts reading `blobs`; what an earlier call left unread is dropped.
    void start(const std::vector<Blob>& blobs);
    /// Queues the copy of the i-th of them to `to`, in order, once its bytes are in RAM.
    void copy(int i, uint64_t to, cudaStream_t stream);
    void stop() { stager_.finish(); }

    /// Over the copier's life: seconds waited for reads, bytes copied, blobs the file cache held, its pages read first.
    struct Totals {
        double wait_s = 0;
        uint64_t bytes = 0;
        int64_t cached = 0, missing_pages = 0;
        int64_t warm = 0;   ///< blobs the RAM tier or the application cache held
    };
    Totals totals() const { return totals_; }

private:
    /// Where a blob comes from: the buffer of the stager's `job`, or `ram` itself without one.
    struct From {
        const uint8_t* ram = nullptr;   ///< where the source has it in RAM, or null
        int job = -1;
    };
    prefill::Stager::Job job(const Blob& b, const uint8_t* ram);

    core::FileExpertSource& src_;
    std::vector<uint64_t> layer_bytes_;
    std::vector<Blob> reading_;
    std::vector<From> from_;   // [blob]
    prefill::Stager stager_;
    std::vector<unsigned char> pages_;
    Totals totals_;
};

}  // namespace basalt::next
