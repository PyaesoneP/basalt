// src/core/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/kv_arena.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace basalt::core {

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes, vmm::Backing where) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    // (a granule of either memory: an array may have pages in both)
    gran_ = vmm::supported(where) ? std::max(vmm::granularity(Backing::Device), vmm::granularity(Backing::Host)) : 0;
    if (gran_ == 0) {
        err = "KvArena: the elastic KV needs the driver's virtual memory management, which this GPU or driver does "
              "not offer";
        return false;
    }
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        a.in_vram = where == Backing::Device ? a.reserved : 0;
        a.base = vmm::reserve(a.reserved);
        if (a.base == nullptr) {
            err = "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(a);
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::set_in_ram_from(size_t i, int64_t cells) {
    if (i >= arrays_.size()) return;
    Array& a = arrays_[i];
    const uint64_t bytes = (uint64_t) (std::max<int64_t>(cells, 0) / page_cells_) * a.page_bytes;
    a.in_vram = std::min(a.reserved, (bytes + gran_ / 2) / gran_ * gran_);
}

void KvArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    for (Array& a : arrays_) {
        for (const Extent& x : a.extents) vmm::unmap(a.base + x.off, x.bytes, x.handle);
        vmm::release_range(a.base, a.reserved);
    }
    arrays_.clear();
    cells_ = 0;
    pages_ = 0;
}

std::vector<const uint8_t*> KvArena::seams() const {
    std::vector<const uint8_t*> at;
    for (const Array& a : arrays_)
        if (a.in_vram > 0 && a.in_vram < a.reserved) at.push_back(a.base + a.in_vram);
    return at;
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    const int64_t pages = std::min<int64_t>(pages_, (std::max<int64_t>(cells, 0) + page_cells_ - 1) / page_cells_);
    if (pages == 0) return 0;
    return std::min(a.reserved, ((uint64_t) pages * a.page_bytes + a.tail_bytes + gran_ - 1) / gran_ * gran_);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = pages * page_cells_;
}

uint64_t KvArena::mapped_bytes(Backing where) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.part(a.mapped(), where);
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells, Backing where) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.part(need(a, cells), where);
    return b;
}

uint64_t KvArena::grow_bytes(int64_t cells, Backing where) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.part(std::max(need(a, cells), a.mapped()), where) - a.part(a.mapped(), where);
    return b;
}

bool KvArena::map(int64_t cells, std::string& err) {
    if (const uint64_t want = grow_bytes(cells, Backing::Host); want > 0) {
        // asked first: short of RAM the OS ends a program sooner than the driver fails
        bool known = false;
        const uint64_t room = platform::ram_budget(&known);
        if (known && want > room) {
            err = std::to_string(want >> 20) + " MiB of page-locked RAM for the KV pools: " + std::to_string(room >> 20) +
                  " MiB are free past the reserve (--ram-reserve-mib)";
            return false;
        }
    }
    bool any = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            const Backing where = at < a.in_vram ? Backing::Device : Backing::Host;
            uint64_t end = where == Backing::Device ? std::min(want, a.in_vram) : want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
            const unsigned long long h = vmm::map(a.base + at, end - at, nullptr, where);
            if (h == 0) {
                (void) cudaGetLastError();
                recount();
                err = where == Backing::Host ? "the driver cannot page-lock RAM for the KV pools"
                                             : "the driver has no VRAM for the KV pools";
                return false;
            }
            a.extents.push_back({at, end - at, h});
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            if (where == Backing::Host) {   // the CPU's to fill: the device's memset refuses RAM mapped here
                std::memset(a.base + at, 0, (size_t) (end - at));
                if (have > 0) std::memcpy(a.base + at, a.contents.data() + at, (size_t) have);
                continue;
            }
            if (cudaMemset(a.base + at, 0, (size_t) (end - at)) != cudaSuccess ||
                (have > 0 && cudaMemcpy(a.base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                recount();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            any = true;
        }
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (any && cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    bool synced = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        while (!a.extents.empty() && a.extents.back().off >= want) {
            if (!synced) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("the device failed before the KV pools shrank: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                synced = true;
            }
            const Extent x = a.extents.back();
            if (!vmm::unmap(a.base + x.off, x.bytes, x.handle)) {
                recount();
                err = "the driver refused to release a KV pool mapping";
                return false;
            }
            a.extents.pop_back();
        }
    }
    recount();
    return true;
}

}  // namespace basalt::core
