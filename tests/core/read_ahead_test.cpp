// The application cache's read-ahead (FileExpertSource::read_ahead) on a synthetic EXL3 in-place pack, or on a mapped
// pack of contiguous blobs (plain): whatever the order of predictions, batches, cancels, promotions and evictions,
// every blob a batch returns is the bytes written to the file.
// usage: read_ahead_test [small] [plain]  (small: a cache of 10 slots a layer for 16 experts, so claims evict; else
// nothing is evicted.  plain: a mapped pack whose layers have two blob sizes, so the cache keeps two size classes)
// Every 150 rounds the cache's lendable segment is lent (as a long prompt borrows it for its rows) and given back:
// all of it, or its first half while the batches keep using the other half's cache places.
#include "basalt/core/file_expert_source.hpp"
#include "basalt/core/expert_readers.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr int64_t kLayers = 3;
int64_t kExperts = 8;
constexpr uint64_t kRole = 256, kBlob = 3 * kRole, kRegion = 8192;

// One shard: an 8-byte header, then a page-aligned region per expert holding its roles as down(0) gate(256) up(512),
// each role's bytes a pattern of its own.
uint64_t region_of(int64_t l, int64_t e) { return 4096 + (uint64_t) (l * kExperts + e) * kRegion; }

// byte i of (l, e)'s region in the shard, or of its blob in the mapped pack
uint8_t pattern(int64_t l, int64_t e, uint64_t i) { return (uint8_t) (l * 97 + e * 31 + i * 13 + i / kRole); }

void write_shard(const fs::path& path) {
    std::vector<uint8_t> bytes(region_of(kLayers - 1, kExperts - 1) + kRegion, 0);
    const uint64_t hl = 8;
    std::memcpy(bytes.data(), &hl, 8);
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kExperts; ++e)
            for (uint64_t i = 0; i < kBlob; ++i) bytes[region_of(l, e) + i] = pattern(l, e, i);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    require((bool) out, "could not write the synthetic shard");
}

// The mapped pack: layer l's blobs one after another from `off[l]`, each `size[l]` bytes
void write_plain(const fs::path& path, const std::vector<uint64_t>& off, const std::vector<uint64_t>& size) {
    std::vector<uint8_t> bytes(off.back() + size.back() * (uint64_t) kExperts, 0);
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kExperts; ++e)
            for (uint64_t i = 0; i < size[(size_t) l]; ++i) bytes[off[(size_t) l] + (uint64_t) e * size[(size_t) l] + i] = pattern(l, e, i);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    require((bool) out, "could not write the synthetic pack");
}

// A batch of layer l's experts: every blob it returns, once ready, is the mapped file's.
void batch(basalt::core::FileExpertSource& src, int64_t l, const std::vector<int32_t>& ids) {
    std::vector<const uint8_t*> got(ids.size(), nullptr);
    std::vector<char> pending(ids.size(), 0);
    require(src.layer_blobs_start(l, ids.data(), (int) ids.size(), got.data(), (bool*) pending.data()),
            "a batch failed");
    for (size_t i = 0; i < ids.size(); ++i)
        if (pending[i]) src.blob_wait((int) i);
    // EXL3: the blob is its roles reordered, checked against the source's copy; the mapped pack's blob is the bytes
    // written, checked against them (the source's own copy now comes through the cache too)
    const auto& lay = basalt::kernels::cpu::expert_layout();
    for (size_t i = 0; i < ids.size(); ++i) {
        bool same = got[i] != nullptr;
        if (same && lay.extents()) {
            std::vector<uint8_t> want(kBlob, 0);
            same = src.copy_blob(l, ids[i], want.data()) && std::memcmp(got[i], want.data(), kBlob) == 0;
        }
        for (uint64_t b = 0; same && !lay.extents() && b < lay.blob_bytes(l); ++b) same = got[i][b] == pattern(l, ids[i], b);
        require(same, "layer " + std::to_string(l) + " expert " + std::to_string(ids[i]) + ": the batch's blob is not the file's");
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    try {
        // the application cache, in one-page slots (about 130, or 30 for 48 experts); set before the source reads it
        bool small = false, plain = false;
        for (int a = 1; a < argc; ++a) {
            small = small || std::string(argv[a]) == "small";
            plain = plain || std::string(argv[a]) == "plain";
        }
        if (small) kExperts = 16;
        // unbuffered reads need a disk-backed file system: the build directory, not a tmpfs /tmp
        const fs::path dir = fs::current_path() / ("read_ahead_test_" + std::to_string(std::random_device{}()) +
                                                   (small ? "_small" : "") + (plain ? "_plain" : ""));
        fs::create_directories(dir);
        struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{dir};
        std::string err;
        uint64_t row = 0;   // the bytes of one slot per layer, each rounded to a page
        if (plain) {   // two native formats: layers 0 and 2 take the larger blob, layer 1 the smaller
            NativeFmt big, little;
            require(native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, big, err) &&
                    native_fmt(GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL, 2560, 640, little, err), "native formats: " + err);
            std::vector<uint64_t> off((size_t) kLayers), size((size_t) kLayers);
            std::ostringstream layout;
            uint64_t at = 0;
            for (int64_t l = 0; l < kLayers; ++l) {
                const NativeFmt& f = l == 1 ? little : big;
                off[(size_t) l] = at;
                size[(size_t) l] = (uint64_t) f.bytes;
                layout << l << " " << (l == 1 ? GGML_TYPE_IQ2_XS : GGML_TYPE_IQ3_XXS) << " " << GGML_TYPE_IQ4_NL << " "
                       << at << " " << f.bytes << "\n";
                at += (uint64_t) f.bytes * (uint64_t) kExperts;
                row += ((uint64_t) f.bytes + 4095) & ~4095ull;
            }
            require(expert_layout_load_text(layout.str(), kLayers, kExperts, err, 2560, 640), "layout: " + err);
            write_plain(dir / "experts.bin", off, size);
        } else {
            const fs::path shard = dir / "model-00001.safetensors";
            write_shard(shard);
            std::ostringstream layout;
            layout << "# experts v8: EXL3 in place (n_expert " << kExperts << ")\n";
            for (int64_t l = 0; l < kLayers; ++l)
                layout << l << " 162 162 " << (uint64_t) l * kBlob * kExperts << " " << kBlob
                       << " 162 4 16 128 260 272 384 516 528 640 256 256 512 256 0 256\n";
            require(expert_layout_load_text(layout.str(), kLayers, kExperts, err, 2560, 640), "layout: " + err);
            std::ostringstream idx;
            idx << "# basalt exl3 experts v2: the region file is the experts.exl3 section, at 0\n";
            for (int64_t l = 0; l < kLayers; ++l)
                for (int64_t e = 0; e < kExperts; ++e) idx << l << " " << e << " " << region_of(l, e) << "\n";
            require(expert_layout_load_index(idx.str(), shard.string(), 0, fs::file_size(shard), err),
                    "region table: " + err);
            row = kLayers * 4096;
        }

        FileExpertSource src;
        const uint64_t kLend = 4 * row;   // four slots per layer
        // about 130 slots (every blob fits), or 10 a layer for 16 experts (claims evict)
        src.set_direct_cache(plain ? (small ? 10 : 43) * row : (uint64_t) ((small ? 0.000115 : 0.0005) * 1073741824.0), kLend);
        require(src.open(FileRange((dir / "experts.bin").string()), kLayers, kExperts, err), "open: " + err);
        batch(src, 0, {0});
        if (src.warm_blob(0, 0) == nullptr) {   // the file system refused unbuffered reads: no application cache
            std::cout << "read_ahead_test: SKIP (no unbuffered reads in " << dir << ")\n";
            return 0;
        }
        if (plain) {   // the prompt path's view: each blob one range of the file, read by the caller, not blob()
            for (int64_t l = 0; l < kLayers; ++l)
                for (int64_t e = 0; e < kExperts; ++e) {
                    FilePiece pc[3];
                    const uint64_t bytes = expert_layout().blob_bytes(l);
                    require(src.file_pieces(l, e, pc) == 1 && pc[0].bytes == bytes, "a mapped blob is not one file range");
                    std::vector<uint8_t> got(bytes, 0);
                    require(read_file_pieces(pc, 1, got.data()), "a mapped blob's range was not read whole");
                    for (uint64_t b = 0; b < bytes; ++b)
                        require(got[b] == pattern(l, e, b), "a mapped blob's range is not the file's");
                }
        }

        // predictions of a later layer survive an earlier layer's batch; a layer's batch takes its predicted blobs
        const int32_t p1[4] = {0, 1, 2, 3};
        src.read_ahead(1, p1, 4);
        batch(src, 0, {4, 5});
        batch(src, 1, {2, 0, 6});
        // a prediction the layer did not route is dropped (or lands unused); the expert is read again when asked
        const int32_t p2[3] = {1, 2, 3};
        src.read_ahead(2, p2, 3);
        batch(src, 2, {7});
        batch(src, 2, {1, 3});
        // random interleavings: predictions for the next two layers, then the layer's batch, as the decode runs them
        std::mt19937 rng(12345);
        int lends = 0, cards = 0;
        const bool lendable = src.lend_bytes() > 0 && cudaGetDeviceCount(&cards) == cudaSuccess && cards > 0;   // it is page-locked
        for (int round = 0; round < 1200; ++round) {
            const int64_t l = round % kLayers;   // layers in decode order, window after window
            for (int64_t t = l; t < l + 2 && t < kLayers; ++t) {
                int32_t p[4];
                for (int32_t& x : p) x = (int32_t) (rng() % kExperts);
                src.read_ahead(t, p, 1 + (int) (rng() % (small ? 2 : 4)));
            }
            std::vector<int32_t> ids;
            for (int j = 0, n = 1 + (int) (rng() % 4); j < n; ++j) {
                const int32_t e = (int32_t) (rng() % kExperts);
                bool dup = false;
                for (int32_t x : ids) dup |= x == e;
                if (!dup) ids.push_back(e);
            }
            batch(src, l, ids);
            // a long prompt borrows the segment while predictions are queued: no read lands in it while it is lent,
            // and no batch afterwards returns a blob from it that is not the file's (the batches check every blob)
            if (round % 150 == 149 && lendable) {
                const int32_t q[4] = {0, 1, 2, 3};
                src.read_ahead((l + 1) % kLayers, q, 4);
                const uint64_t part = lends % 2 == 0 ? kLend : kLend / 2;   // a prompt narrower than the segment
                uint8_t* rows = (uint8_t*) src.lend(part);
                require(rows != nullptr, "the segment was not lent");
                require(src.lend(part) == nullptr, "the segment was lent twice");
                std::memset(rows, 0xAB, part);
                for (int k = 0; k < 4; ++k) batch(src, (l + 1 + k) % kLayers, {(int32_t) (k % kExperts)});
                for (int k = 0; k < 2 * kLayers; ++k) batch(src, k % kLayers, {(int32_t) ((k * 5 + 1) % kExperts)});
                for (uint64_t i = 0; i < part; ++i)
                    require(rows[i] == 0xAB, "a read landed in the lent segment");
                src.return_lent();
                ++lends;
            }
        }
        if (lendable) require(lends == 8, "the segment was lent " + std::to_string(lends) + " times");
        else std::cout << "read_ahead_test: no lendable segment (or no card to page-lock it); lending not checked\n";
        src.close();
        std::cout << "read_ahead_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "read_ahead_test: " << error.what() << '\n';
        return 1;
    }
}
