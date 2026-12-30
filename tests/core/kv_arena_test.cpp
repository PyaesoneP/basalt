// The elastic KV pools (kv_arena.hpp).  Mapping backs whole pages of every array, zeroed; unmapping gives the VRAM
// back and keeps the cells below the cut exactly as they were; the addresses never move.  The same over page-locked RAM,
// which the card and the CPU both reach at the arena's address.  Needs a CUDA device with virtual memory management
// (exits 77 without one).
#include "basalt/core/kv_arena.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

size_t free_vram() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

// every byte of the first `bytes` of `p` equals `v`
bool all(const uint8_t* p, uint64_t bytes, uint8_t v) {
    std::vector<uint8_t> h((size_t) bytes);
    if (cudaMemcpy(h.data(), p, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (const uint8_t x : h)
        if (x != v) return false;
    return true;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    // INT8 geometry of one QSA layer: per page of 64 cells, 4 KV heads x 128 codes (K, V) and 2 scales each (K, V)
    constexpr int64_t kPage = 64, kPages = 4096;
    const std::vector<uint64_t> page_bytes = {kPage * 4 * 128, kPage * 4 * 128, kPage * 4 * 2 * 2, kPage * 4 * 2 * 2};
    basalt::core::KvArena a;
    std::string err;
    if (!a.open(page_bytes, kPages, kPage, err)) {
        if (err.find("virtual memory management") != std::string::npos) {
            std::printf("%s: skipped\n", err.c_str());
            return 77;
        }
        return fail("open", err);
    }
    if (a.cells() != 0 || a.mapped_bytes() != 0 || a.max_cells() != kPages * kPage) return fail("open sizes");
    std::vector<uint8_t*> base;
    for (size_t i = 0; i < page_bytes.size(); ++i) base.push_back(a.array(i));
    // back 10000 cells: whole pages, and whole granules of each array
    if (!a.map(10000, err)) return fail("map", err);
    if (a.cells() < 10000 || a.cells() % kPage != 0) return fail("map cells");
    if (a.grow_bytes(10000) != 0 || a.mapped_bytes() != a.bytes_for(10000)) return fail("map bytes");
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t b = (uint64_t) a.cells() / kPage * page_bytes[i];
        if (!all(a.array(i), b, 0)) return fail("fresh pages are zero");
        if (cudaMemset(a.array(i), (int) (i + 1), (size_t) b) != cudaSuccess) return fail("write");
    }
    // back 200000 cells: the old cells kept, the new ones zero, the same addresses
    const int64_t c0 = a.cells();
    const size_t before = free_vram();
    const uint64_t add = a.grow_bytes(200000);
    if (add == 0 || !a.map(200000, err) || a.cells() < 200000) return fail("map more", err);
    if (before - free_vram() + (4u << 20) < add) return fail("VRAM taken");
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        if (a.array(i) != base[i]) return fail("address moved");
        const uint64_t b0 = (uint64_t) c0 / kPage * page_bytes[i], b1 = (uint64_t) 200000 / kPage * page_bytes[i];
        if (!all(a.array(i), b0, (uint8_t) (i + 1))) return fail("old cells kept");
        if (!all(a.array(i) + b0, b1 - b0 - page_bytes[i], 0)) return fail("new cells zero");
    }
    // give back down to 10000: the VRAM back, the first cells as they were
    const size_t mid = free_vram();
    if (!a.unmap(10000, err) || a.cells() != c0) return fail("unmap", err);
    if (free_vram() - mid + (4u << 20) < add) return fail("VRAM not given back");
    for (size_t i = 0; i < page_bytes.size(); ++i)
        if (!all(a.array(i), (uint64_t) c0 / kPage * page_bytes[i], (uint8_t) (i + 1))) return fail("kept after unmap");
    // to nothing, then the whole context
    if (!a.unmap(0, err) || a.cells() != 0 || a.mapped_bytes() != 0) return fail("unmap all", err);
    if (!a.map(a.max_cells(), err) || a.cells() != a.max_cells()) return fail("map all", err);
    a.close();
    if (a.valid()) return fail("close");

    // a row array with a tail (the indexer's pooled keys: a row per page and two spare rows) and a table filled from
    // the host (the rope tables) beside a cache array
    {
        constexpr uint64_t kRow = 512, kTab = 128;
        std::vector<uint8_t> table((size_t) (kPages * kTab));
        for (size_t i = 0; i < table.size(); ++i) table[i] = (uint8_t) (i * 7 + 3);
        basalt::core::KvArena b;
        if (!b.open({kPage * 64, kRow, kPage * kTab / 64}, kPages, kPage, err, {0, 2 * kRow, 0})) return fail("open tail", err);
        b.set_contents(2, table);
        if (!b.map(1, err) || b.cells() < kPage) return fail("map one page", err);
        // the first page and the spare rows past it are backed
        if (!all(b.array(1), 3 * kRow, 0)) return fail("rows with a tail");
        const int64_t want = 10000;
        if (!b.map(want, err) || b.cells() < want) return fail("map tail", err);
        const uint64_t pages = (uint64_t) b.cells() / kPage;
        if (!all(b.array(1), (pages + 2) * kRow, 0)) return fail("tail rows backed");
        std::vector<uint8_t> got((size_t) (pages * kPage * kTab / 64));
        if (cudaMemcpy(got.data(), b.array(2), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read table");
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != table[i]) return fail("table filled from the host");
        // given back and mapped again, the table is filled again; the cells count never runs ahead of the tail
        if (!b.unmap(0, err) || b.cells() != 0 || !b.map(want, err)) return fail("remap", err);
        if (cudaMemcpy(got.data(), b.array(2), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read table");
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != table[i]) return fail("table refilled");
        if (!b.map(b.max_cells(), err) || b.cells() != b.max_cells() || !all(b.array(1), (kPages + 2) * kRow, 0))
            return fail("map all with a tail", err);
    }
    // on a grid, one deep map is given back to the first grid line at or above the cut, the cells below kept
    {
        constexpr int64_t kGrid = 128 * kPage;
        basalt::core::KvArena d;
        if (!d.open(page_bytes, kPages, kPage, err)) return fail("open grid", err);
        d.set_extent_cells(kGrid);
        if (!d.map(kGrid, err) || !d.map(8 * kGrid, err) || d.cells() < 8 * kGrid) return fail("map grid", err);
        if (cudaMemset(d.array(0), 0x5a, (size_t) (3 * kGrid / kPage * page_bytes[0])) != cudaSuccess) return fail("fill grid");
        if (!d.unmap(2 * kGrid + 1, err) || d.cells() != 3 * kGrid || d.mapped_bytes() != d.bytes_for(3 * kGrid))
            return fail("unmap to the grid", err);
        if (!all(d.array(0), 3 * kGrid / kPage * page_bytes[0], 0x5a)) return fail("kept below the grid line");
        basalt::core::KvArena one;
        if (!one.open(page_bytes, kPages, kPage, err) || !one.map(kGrid, err) || !one.map(8 * kGrid, err) ||
            !one.unmap(2 * kGrid + 1, err) || one.mapped_bytes() != one.bytes_for(8 * kGrid))
            return fail("one mapping per call stays", err);
    }
    // backed by page-locked RAM: zeroed, written by the card and read by the CPU (and back) in place, copied both ways
    // across the seams of its mappings; growing and giving back keep the cells below and the address; no VRAM taken
    if (basalt::core::vmm::supported(basalt::core::vmm::Backing::Host)) {
        constexpr int64_t kStep = 65536, kCtx = 5 * kStep + 1000;
        constexpr uint64_t kRow = 528, kWide = 1024;
        basalt::core::KvArena h;
        if (!h.open({kRow, kWide}, kCtx, 1, err, {}, basalt::core::vmm::Backing::Host)) return fail("open host", err);
        h.set_extent_cells(kStep);
        uint8_t* const p = h.array(0);
        const size_t v0 = free_vram();
        // more than the RAM budget: refused before anything is page-locked
        bool known = false;
        const uint64_t reserve = basalt::platform::ram_reserve();
        basalt::platform::ram_budget(&known);
        if (known) {
            basalt::platform::set_ram_reserve(basalt::platform::ram_budget() + reserve);
            std::string e;
            if (h.map(3 * kStep, e) || e.empty() || h.cells() != 0) return fail("a map past the RAM budget is refused");
            basalt::platform::set_ram_reserve(reserve);
        }
        if (!h.map(3 * kStep, err) || h.cells() < 3 * kStep) return fail("map host", err);
        if (v0 - std::min(v0, free_vram()) > (8u << 20)) return fail("a host arena took VRAM");
        const uint64_t b2 = 2 * kStep * kRow, b3 = 3 * kStep * kRow;
        for (uint64_t i = 0; i < b3; i += 509)
            if (p[i] != 0) return fail("fresh host pages are zero");
        void* d = nullptr;
        if (cudaMalloc(&d, (size_t) b3) != cudaSuccess || cudaMemset(d, 0x3c, (size_t) b3) != cudaSuccess ||
            cudaMemcpyAsync(p, d, (size_t) b3, cudaMemcpyDeviceToHost, nullptr) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess)
            return fail("the card writes RAM");
        for (uint64_t i = 0; i < b3; ++i)
            if (p[i] != 0x3c) return fail("the CPU reads the card's bytes");
        for (uint64_t i = 0; i < b3; ++i) p[i] = (uint8_t) (i * 31 + (i >> 13));
        if (cudaMemset(d, 0, (size_t) b3) != cudaSuccess ||
            cudaMemcpyAsync(d, p, (size_t) b3, cudaMemcpyHostToDevice, nullptr) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess)
            return fail("copy to the card");
        std::vector<uint8_t> got((size_t) b3);
        if (cudaMemcpy(got.data(), d, (size_t) b3, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read back");
        for (uint64_t i = 0; i < b3; ++i)
            if (got[(size_t) i] != (uint8_t) (i * 31 + (i >> 13))) return fail("copied across the seams");
        if (!h.map(h.max_cells(), err) || h.cells() != h.max_cells() || h.array(0) != p) return fail("grow host", err);
        if (cudaMemcpyAsync(p + b3, d, (size_t) b2, cudaMemcpyDeviceToHost, nullptr) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess || std::memcmp(p + b3, got.data(), (size_t) b2) != 0)
            return fail("copy from the card");
        if (!h.unmap(2 * kStep, err) || h.cells() < 2 * kStep || h.mapped_bytes() != h.bytes_for(2 * kStep))
            return fail("give host back", err);
        if (std::memcmp(p, got.data(), (size_t) b2) != 0) return fail("host cells kept");
        if (!h.map(3 * kStep, err)) return fail("map host again", err);
        for (uint64_t i = b3 - 4096; i < b3; ++i)
            if (p[i] != 0) return fail("remapped host pages are zero");
        cudaFree(d);
    }
    // one array with its first cells in VRAM and the others in page-locked RAM, beside one all in VRAM: one address range, copied
    // across the seam both ways, each kind of memory counted alone, the tail given back alone
    if (basalt::core::vmm::supported(basalt::core::vmm::Backing::Host)) {
        constexpr int64_t kStep = 65536, kCtx = 4 * kStep;
        constexpr uint64_t kRow = 256;
        using Backing = basalt::core::vmm::Backing;
        basalt::core::KvArena s;
        if (!s.open({kRow, kRow}, kCtx, 1, err)) return fail("open split", err);
        s.set_extent_cells(kStep);
        s.set_in_ram_from(0, kStep);
        const uint64_t card = kStep * kRow, whole = kCtx * kRow;
        if (s.bytes_for(kCtx, Backing::Host) != whole - card || s.bytes_for(kCtx, Backing::Device) != whole + card)
            return fail("split sizes");
        if (s.grow_bytes(kStep, Backing::Host) != 0) return fail("the first cells take no RAM");
        const size_t v0 = free_vram();
        if (!s.map(kCtx, err) || s.cells() != kCtx) return fail("map split", err);
        if (s.mapped_bytes(Backing::Host) != whole - card || s.mapped_bytes(Backing::Device) != whole + card)
            return fail("split backing");
        if (v0 - std::min(v0, free_vram()) > whole + card + (8u << 20)) return fail("the cells in RAM took VRAM");
        uint8_t* const p = s.array(0);
        if (s.seams() != std::vector<const uint8_t*>{p + card}) return fail("the seam");
        if (!all(p, card, 0) || !all(p + card, whole - card, 0)) return fail("fresh split pages are zero");
        // a kernel's one launch reads and writes both sides; the driver's copies take a side each
        void* d = nullptr;
        if (cudaMalloc(&d, (size_t) whole) != cudaSuccess || cudaMemset(d, 0x3c, (size_t) card) != cudaSuccess ||
            cudaMemset((uint8_t*) d + card, 0x3d, (size_t) (whole - card)) != cudaSuccess)
            return fail("fill split");
        basalt::kernels::copy_from_mapped((float*) p, (const float*) d, (int64_t) (whole / 4), nullptr);
        if (cudaMemset(d, 0, (size_t) whole) != cudaSuccess) return fail("clear");
        basalt::kernels::copy_from_mapped((float*) d, (const float*) p, (int64_t) (whole / 4), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("a kernel across the seam");
        if (!all((const uint8_t*) d, card, 0x3c) || !all((const uint8_t*) d + card, whole - card, 0x3d)) return fail("read across the seam");
        if (p[card] != 0x3d || p[whole - 1] != 0x3d) return fail("the card's bytes past the seam");
        cudaFree(d);
        if (!s.unmap(2 * kStep, err) || s.cells() != 2 * kStep || s.mapped_bytes(Backing::Host) != card)
            return fail("give split back", err);
        if (!all(p, card, 0x3c) || !all(p + card, card, 0x3d)) return fail("split cells kept");
        if (!s.unmap(0, err) || s.mapped_bytes() != 0) return fail("unmap split", err);
    }
    std::puts("kv arena: whole pages backed and zeroed on demand, given back past the cut, addresses fixed, mappings "
              "on a grid; the same over page-locked RAM, and split between the two");
    return 0;
}
