// src/next/act/blob_copier.cpp - see blob_copier.hpp.
#include "next/act/blob_copier.hpp"

#include "basalt/platform/mapped_file.hpp"
#include "next/act/device.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::next {

BlobCopier::BlobCopier(core::FileExpertSource& src, std::vector<uint64_t> layer_bytes, int depth) : src_(src), layer_bytes_(std::move(layer_bytes)) {
    stager_.kRing = depth;
    if (!stager_.init((size_t) *std::max_element(layer_bytes_.begin(), layer_bytes_.end()), 8)) throw Failure("cannot start the experts' readers");
}

prefill::Stager::Job BlobCopier::job(const Blob& b, const uint8_t* ram) {
    const uint64_t bytes = layer_bytes_[(size_t) b.layer];
    if (ram != nullptr) {
        prefill::Stager::Job j{};
        j.src = ram, j.bytes = (size_t) bytes;
        return j;
    }
    int fd = -1;
    uint64_t off = 0;
    const bool in_file = src_.file_extent(b.layer, b.expert, fd, off);
    if (prefill::Stager::Job pieces; !in_file && prefill::make_piece_job(src_, b.layer, b.expert, pieces)) return pieces;
    const uint8_t* const at = in_file ? src_.mapped_blob(b.layer, b.expert) : src_.blob(b.layer, b.expert);
    if (at == nullptr) throw Failure("expert " + std::to_string(b.layer) + "/" + std::to_string(b.expert) + " cannot be read");
    prefill::Stager::Job j = prefill::make_job(src_, b.layer, b.expert, at, (size_t) bytes);
    if (!in_file) return j;
    const platform::CachedPages c = platform::cached_pages(at, bytes, pages_);
    if (c.cached * 2 < c.pages) return j;
    platform::prefetch_missing(at, pages_);   // the missing runs are asked for at once, the reader then waits on those alone
    totals_.missing_pages += (int64_t) (c.pages - c.cached);
    ++totals_.cached;
    j.fd = -1, j.off = 0;
    return j;
}

void BlobCopier::start(const std::vector<Blob>& blobs) {
    stager_.finish();
    std::vector<prefill::Stager::Job> jobs;
    from_.clear();
    for (const Blob& b : blobs) {
        From& f = from_.emplace_back(From{src_.warm_blob(b.layer, b.expert)});
        totals_.warm += f.ram != nullptr;
        if (f.ram != nullptr && src_.pinned(b.layer, b.expert)) continue;
        f.job = (int) jobs.size();
        jobs.push_back(job(b, f.ram));
    }
    reading_ = blobs;
    stager_.start(std::move(jobs));
}

void BlobCopier::copy(int i, uint64_t to, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    const Blob& b = reading_[(size_t) i];
    const From& f = from_[(size_t) i];
    const uint8_t* const at = f.job < 0 ? f.ram : stager_.wait(f.job);
    if (f.job >= 0 && f.ram != nullptr && !src_.still_warm(b.layer, b.expert, f.ram))
        if (!src_.copy_blob(b.layer, b.expert, const_cast<uint8_t*>(at))) throw Failure("an expert's bytes cannot be read again");
    totals_.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t bytes = layer_bytes_[(size_t) b.layer];
    totals_.bytes += bytes;
    check(cudaMemcpyAsync((void*) to, at, (size_t) bytes, cudaMemcpyHostToDevice, stream), "an expert's copy to the card");
    if (f.job >= 0) stager_.issued_one(f.job, stream);
}

}  // namespace basalt::next
