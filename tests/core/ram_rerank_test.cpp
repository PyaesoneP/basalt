// The resident RAM copy's re-rank.
//   ram_rerank_test         the choice of moves (detail::choose_rerank_moves): the pairing, the margin, the minimum
//                           uses and the order of the gains (CPU only).
//   ram_rerank_test swap    FileExpertSource::rerank_swap on a synthetic EXL3 in-place pack with an application cache
//                           and a resident copy beside a small GPU expert cache: a move copies the cached blob into
//                           the copy and frees its slot, the refusals change nothing, and every blob a batch returns
//                           afterwards, through evictions, is still the file's (needs a CUDA device; exits 77 without).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/file_expert_source.hpp"
#include "basalt/core/expert_tier_plans.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void choose() {
    // 2 layers x 6 experts; 0-2 resident, 3-5 outside; layer 1's expert 5 is not whole in the cache
    std::vector<float> heat = {0, 2, 4, 10, 5, 1,     // layer 0: 3 beats 0 (10 > 3 x 0); 4 does not beat 1 (5 <= 6)
                               1, 5, 9, 30, 20, 50};  // layer 1: 5 is not movable; 3 beats 0, 4 beats 1, 2 stays
    const auto resident = [](int64_t, int64_t e) { return e < 3; };
    const auto movable = [](int64_t l, int64_t e) { return e >= 3 && !(l == 1 && e == 5); };
    const std::vector<detail::RerankMove> m = detail::choose_rerank_moves(heat, 2, 6, resident, movable);
    require(m.size() == 3, "3 moves, got " + std::to_string(m.size()));
    const int want[3][3] = {{1, 3, 0}, {1, 4, 1}, {0, 3, 0}};   // by gain: 29, 15, 10
    for (int i = 0; i < 3; ++i)
        require(m[(size_t) i].layer == want[i][0] && m[(size_t) i].in == want[i][1] && m[(size_t) i].out == want[i][2],
                "move " + std::to_string(i) + " is (" + std::to_string(m[(size_t) i].layer) + ", " +
                    std::to_string(m[(size_t) i].in) + ", " + std::to_string(m[(size_t) i].out) + ")");
    // exactly the margin is not enough (9 = 3 x 3), and an expert below the minimum uses does not move
    require(detail::choose_rerank_moves({3, 3, 3, 0, 9, 1.5f}, 1, 6, resident, movable).empty(),
            "a move at exactly the margin or below the minimum uses");
    require(detail::choose_rerank_moves(heat, 3, 6, resident, movable).empty(), "counts of the wrong size");
    std::cout << "ram_rerank_test: choice OK (pairing, margin, minimum uses, gain order)\n";
}

constexpr int64_t kLayers = 3, kExperts = 16, kHeld = 2;   // the GPU cache holds experts 0 and 1 of each layer
constexpr uint64_t kRole = 256, kBlob = 3 * kRole, kRegion = 8192;
uint64_t region_of(int64_t l, int64_t e) { return 4096 + (uint64_t) (l * kExperts + e) * kRegion; }

void write_shard(const fs::path& path) {
    std::vector<uint8_t> bytes(region_of(kLayers - 1, kExperts - 1) + kRegion, 0);
    const uint64_t hl = 8;
    std::memcpy(bytes.data(), &hl, 8);
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kExperts; ++e)
            for (uint64_t i = 0; i < kBlob; ++i) bytes[region_of(l, e) + i] = (uint8_t) (l * 97 + e * 31 + i * 13 + i / kRole);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    require((bool) out, "could not write the synthetic shard");
}

bool is_file(FileExpertSource& src, int64_t l, int64_t e, const uint8_t* got) {
    std::vector<uint8_t> want(kBlob, 0);
    return got != nullptr && src.copy_blob(l, e, want.data()) && std::memcmp(got, want.data(), kBlob) == 0;
}

void batch(FileExpertSource& src, int64_t l, const std::vector<int32_t>& ids) {
    std::vector<const uint8_t*> got(ids.size(), nullptr);
    std::vector<char> pending(ids.size(), 0);
    require(src.layer_blobs_start(l, ids.data(), (int) ids.size(), got.data(), (bool*) pending.data()), "a batch failed");
    for (size_t i = 0; i < ids.size(); ++i)
        if (pending[i]) src.blob_wait((int) i);
    for (size_t i = 0; i < ids.size(); ++i)
        require(is_file(src, l, ids[i], got[i]),
                "layer " + std::to_string(l) + " expert " + std::to_string(ids[i]) + ": the batch's blob is not the file's");
}

int swap() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "ram_rerank_test swap: SKIP (no CUDA device)\n";
        return 77;
    }
    // unbuffered reads need a disk-backed file system: the build directory, not a tmpfs /tmp
    const fs::path dir = fs::current_path() / ("ram_rerank_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{dir};
    const fs::path shard = dir / "model-00001.safetensors";
    write_shard(shard);
    std::ostringstream layout;
    layout << "# experts v8: EXL3 in place (n_expert " << kExperts << ")\n";
    for (int64_t l = 0; l < kLayers; ++l)
        layout << l << " 162 162 " << (uint64_t) l * kBlob * kExperts << " " << kBlob
               << " 162 4 16 128 260 272 384 516 528 640 256 256 512 256 0 256\n";
    std::string err;
    require(basalt::kernels::cpu::expert_layout_load_text(layout.str(), kLayers, kExperts, err, 2560, 640), "layout: " + err);
    std::ostringstream idx;
    idx << "# basalt exl3 experts v2: the region file is the experts.exl3 section, at 0\n";
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kExperts; ++e) idx << l << " " << e << " " << region_of(l, e) << "\n";
    require(basalt::kernels::cpu::expert_layout_load_index(idx.str(), shard.string(), 0, fs::file_size(shard), err),
            "region table: " + err);

    FileExpertSource src;
    src.set_direct_cache(64 * 4096);   // 64 one-page slots: fewer than the 42 outside experts plus churn
    require(src.open(FileRange((dir / "experts.bin").string()), kLayers, kExperts, err), "open: " + err);
    batch(src, 0, {0});
    if (src.warm_blob(0, 0) == nullptr) {
        std::cout << "ram_rerank_test swap: SKIP (no unbuffered reads in " << dir << ")\n";
        return 77;
    }
    ExpertCache cache;
    require(cache.open_sized(std::vector<int64_t>((size_t) (kLayers * kHeld), (int64_t) kBlob), kLayers, kExperts, err), err);
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kHeld; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) kBlob), "cache fill " + err);
        }
    // the copy keeps the first experts outside the GPU cache in this rank, as far as the budget goes
    std::vector<std::pair<int32_t, int32_t>> rank;
    for (int32_t e = kHeld; e < kExperts; ++e)
        for (int32_t l = 0; l < kLayers; ++l) rank.emplace_back(l, e);
    require(src.ram().pin_cache_complement(cache.held(), err, false, -1, 0, 20 * kBlob, &rank), "copy: " + err);
    require(src.app_cache_on(), "the application cache is on");
    int32_t out = -1, in = -1;
    for (int32_t e = kHeld; e < kExperts; ++e) {
        if (src.ram().has_resident(0, e) && out < 0) out = e;
        if (!src.ram().has_resident(0, e)) in = e;   // the last expert outside the copy
    }
    require(out >= 0 && in >= 0, "the copy holds some of layer 0's experts and not others");

    // refusals: `in` not in the cache yet; `out` not in the copy; `in` already in the copy
    require(src.rerank_swap(0, in, out) == 0 && src.ram().has_resident(0, out) && !src.ram().has_resident(0, in), "a move of an uncached expert");
    batch(src, 0, {in});
    require(src.in_ram(0, in) && !src.ram().has_resident(0, in), "a batch leaves the expert whole in the cache");
    require(src.rerank_swap(0, in, in) == 0 && src.rerank_swap(0, out, in) == 0, "a move onto an expert outside the copy");
    const uint8_t* before = src.resident_blob(0, out);
    require(src.rerank_swap(0, in, out) == kBlob, "the move copies one blob");
    require(src.ram().has_resident(0, in) && !src.ram().has_resident(0, out) && src.resident_blob(0, in) == before,
            "the moved expert takes the other's place");
    require(is_file(src, 0, in, src.resident_blob(0, in)) && src.warm_blob(0, in) == src.resident_blob(0, in),
            "the moved expert's bytes in the copy are the file's");
    require(src.rerank_swap(0, in, out) == 0, "a move of an expert already in the copy");
    batch(src, 0, {out, in});   // `out` comes back through the cache from the file, `in` from the copy

    // churn: random batches of every layer's outside experts evict and refill the cache, the freed slot among them
    std::mt19937 rng(7);
    for (int round = 0; round < 400; ++round) {
        const int64_t l = (int64_t) (rng() % kLayers);
        std::set<int32_t> pick;
        while (pick.size() < 4) pick.insert((int32_t) (kHeld + rng() % (kExperts - kHeld)));
        batch(src, l, std::vector<int32_t>(pick.begin(), pick.end()));
        if (round % 50 == 49) {   // another move, of whichever cached expert and resident one the layer has now
            int32_t i2 = -1, o2 = -1;
            for (int32_t e = kHeld; e < kExperts; ++e) {
                if (src.ram().has_resident(l, e)) o2 = e;
                else if (src.in_ram(l, e)) i2 = e;
            }
            if (i2 >= 0 && o2 >= 0) {
                require(src.rerank_swap(l, i2, o2) == kBlob, "a later move");
                require(is_file(src, l, i2, src.resident_blob(l, i2)), "a later move's bytes are the file's");
            }
        }
    }
    std::cout << "ram_rerank_test swap: OK (moves, refusals, 400 batches after them)\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "swap") return swap();
        choose();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ram_rerank_test: FAIL: " << e.what() << "\n";
        return 1;
    }
}
