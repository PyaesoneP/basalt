// src/next/act/blob_copier.cpp - see blob_copier.hpp.
#include "next/act/blob_copier.hpp"

#include "basalt/platform/mapped_file.hpp"
#include "next/act/device.hpp"

#include <chrono>

namespace basalt::next {

BlobCopier::BlobCopier(core::FileExpertSource& src, uint64_t blob_bytes, int depth) : src_(src), blob_bytes_(blob_bytes) {
    stager_.kRing = depth;
    if (!stager_.init((size_t) blob_bytes, 8)) throw Failure("cannot start the experts' readers");
}

prefill::Stager::Job BlobCopier::job(const Blob& b) {
    int fd = -1;
    uint64_t off = 0;
    const bool in_file = src_.file_extent(b.layer, b.expert, fd, off);
    const uint8_t* const at = in_file ? src_.mapped_blob(b.layer, b.expert) : src_.blob(b.layer, b.expert);
    if (at == nullptr) throw Failure("expert " + std::to_string(b.layer) + "/" + std::to_string(b.expert) + " cannot be read");
    prefill::Stager::Job j = prefill::make_job(src_, b.layer, b.expert, at, (size_t) blob_bytes_);
    if (!in_file) return j;
    const platform::CachedPages c = platform::cached_pages(at, blob_bytes_, pages_);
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
    jobs.reserve(blobs.size());
    for (const Blob& b : blobs) jobs.push_back(job(b));
    stager_.start(std::move(jobs));
}

void BlobCopier::copy(int i, uint64_t to, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t* const from = stager_.wait(i);
    totals_.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    totals_.bytes += blob_bytes_;
    check(cudaMemcpyAsync((void*) to, from, (size_t) blob_bytes_, cudaMemcpyHostToDevice, stream), "an expert's copy to the card");
    stager_.issued_one(i, stream);
}

}  // namespace basalt::next
