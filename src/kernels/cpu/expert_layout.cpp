// src/kernels/cpu/expert_layout.cpp - the per-layer expert table.  See the header.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/neon.hpp"
#include "basalt/platform/cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include "basalt/platform/compiler.hpp"
#include <sstream>

namespace basalt::kernels::cpu {
namespace {
ExpertLayout g_layout;
}

const ExpertLayout& expert_layout() { return g_layout; }

int cpu_isa_cap() { return 3; }   // no cap

bool cpu_avx512_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 3) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u)) return false;             // OSXSAVE
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0xE6) != 0xE6) return false;          // the OS saves the AVX-512 state
        cpuid(7, 0);
        const unsigned ebx = r[1], ecx = r[2];
        // F, BW, VL, VNNI, VBMI, and BMI2 (the i-quant rows' sign masks)
        return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u) && ((ecx >> 1) & 1u) &&
               ((ebx >> 8) & 1u);
    }();
    return ok;
}

bool cpu_avx2_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 2) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0x6) != 0x6) return false;            // the OS saves the SSE and AVX state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;                    // AVX2
    }();
    return ok;
}

bool cpu_avxvnni_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        if (!((r[1] >> 8) & 1u)) return false;             // BMI2 (the i-quant rows' grid indices)
        platform::cpuid(7, 1, r);
        return ((r[0] >> 4) & 1u) != 0;                    // AVX-VNNI
    }();
    return ok;
}

bool cpu_avxvnni_int8_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        platform::cpuid(7, 1, r);
        return ((r[3] >> 4) & 1u) != 0;                    // AVX-VNNI-INT8
    }();
    return ok;
}

bool cpu_avx1_ok() {
    // AVX (Sandy Bridge, 2011): AVX + OSXSAVE with the OS saving the YMM state; FMA, F16C and AVX2 not needed.
    // From the upstream fork (rwkeyes).
    static const bool ok = [] {
        if (cpu_isa_cap() < 1) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(1, 0, r);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return false;   // OSXSAVE, AVX
        const unsigned long long xcr0 = platform::xgetbv0();
        return (xcr0 & 0x6) == 0x6;
    }();
    return ok;
}

bool cpu_neon_ok() {
    static const bool ok = platform::kArm64 && platform::cpu_has_arm_dotprod();
    return ok;
}

std::string cpu_name() {
    if constexpr (platform::kArm64) {   // no CPUID: the OS's name for the processor
        const std::string name = platform::cpu_info().name;
        return name.empty() ? std::string("Arm64") : name;
    }
    unsigned r[12] = {};
    {
        unsigned x[4];
        platform::cpuid(0x80000000u, 0, x);
        if (x[0] < 0x80000004u) return "unknown";
    }
    for (unsigned i = 0; i < 3; ++i) {
        unsigned x[4];
        platform::cpuid(0x80000002u + i, 0, x);
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = x[j];
    }
    char s[49] = {};
    std::memcpy(s, r, 48);
    std::string name(s);
    const size_t b0 = name.find_first_not_of(' '), b1 = name.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("unknown") : name.substr(b0, b1 - b0 + 1);
}

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) {
    if constexpr (platform::kArm64) {
        q2_0_gguf_rows_multi_neon(w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_any(const float* x, int n, ActQ& a) {
    if constexpr (platform::kArm64) {
        act_quant_q8_1_neon(x, n, a);
        return;
    }
    if (cpu_avx512_ok()) act_quant_q8_1(x, n, a);
    else act_quant_q8_1_avx2(x, n, a);
}


bool expert_layout_load_text(const std::string& text, int64_t n_layers, int64_t n_expert, std::string& err,
                             int64_t n_embd, int64_t n_ff, float swiglu_limit) {
    ExpertLayout L;
    L.n_layers = n_layers;
    L.n_expert = n_expert;
    if (text.empty()) {
        err = "the expert layout is empty";
        return false;
    }
    std::istringstream in(text);
    L.native = true;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, ~0ull);
    L.bytes.assign((size_t) n_layers, 0);
    L.max_blob = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            if (!line.empty() && line[0] == '#') {
                // "# experts vN: ...".  A version this engine does not know may mean columns it would misread,
                // so it is refused rather than parsed as far as the known columns go.
                static const char kHeader[] = "# experts v";
                if (line.compare(0, sizeof kHeader - 1, kHeader) == 0) {
                    L.version = std::atoi(line.c_str() + sizeof kHeader - 1);
                    if (L.version > kExpertLayoutVersion) {
                        err = "the expert layout is v" + std::to_string(L.version) + "; this engine reads up to v" +
                              std::to_string(kExpertLayoutVersion) + " (the model was converted by a newer "
                              "tools/convert/convert.py: update the engine)";
                        return false;
                    }
                }
                // the header records the expert count; a pruned model ships fewer experts than the geometry the
                // caller passes, which is a compile-time default, so the header wins.
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) L.n_expert = std::atoll(line.c_str() + at + 10);
            }
            continue;
        }
        std::istringstream ss(line);
        long long l = -1, gt = -1, dt = -1, ut = -1;
        unsigned long long off = 0, blob = 0;
        // v7 adds the up rows' type as a sixth column
        if (!(ss >> l >> gt >> dt >> off >> blob) || l < 0 || l >= n_layers || (L.version >= 7 && !(ss >> ut))) {
            err = "expert layout: a malformed line: " + line;
            return false;
        }
        NativeFmt f;
        if (!native_fmt((int) gt, (int) dt, n_embd, n_ff, f, err, swiglu_limit, (int) ut)) return false;
        if (f.exl3) {
            // v8: the blob is the expert's region as the engine assembles it - [gate | up | down], each role's suh,
            // svh, mul1 and trellis contiguous as in the file. The 9 columns are the parts' offsets in the assembled
            // blob, the 6 after them each role's (start, bytes) inside the file's region (tools/exl3_pack.py).
            if (L.version < 8) {
                err = "expert layout: layer " + std::to_string(l) + " is EXL3, which needs a v8 line";
                return false;
            }
            unsigned long long o[9], rg[6];
            for (auto& v : o)
                if (!(ss >> v)) {
                    err = "expert layout: an EXL3 line needs 9 part offsets: " + line;
                    return false;
                }
            for (auto& v : rg)
                if (!(ss >> v)) {
                    err = "expert layout: an EXL3 line needs 3 role ranges: " + line;
                    return false;
                }
            if (L.role_at.empty()) L.role_at.assign((size_t) (3 * L.n_layers), 0),
                L.role_n.assign((size_t) (3 * L.n_layers), 0);
            uint64_t at = 0;
            for (int r = 0; r < 3; ++r) {
                f.x3_suh[r] = o[3 * r], f.x3_svh[r] = o[3 * r + 1], f.x3_tr[r] = o[3 * r + 2];
                L.role_at[(size_t) (3 * l + r)] = rg[2 * r];
                L.role_n[(size_t) (3 * l + r)] = rg[2 * r + 1];
                // each role's parts lie inside its assembled range (the mul1 tensor sits between svh and the
                // trellis), the trellis 4-byte aligned
                if (f.x3_suh[r] < at || f.x3_svh[r] < f.x3_suh[r] || f.x3_tr[r] < f.x3_svh[r] || f.x3_tr[r] % 4 ||
                    f.x3_tr[r] >= at + rg[2 * r + 1]) {
                    err = "expert layout: layer " + std::to_string(l) + ": EXL3 part offsets out of place";
                    return false;
                }
                at += rg[2 * r + 1];
            }
            if (at > blob || blob - at >= 256 || blob % 16) {   // (the blob is the roles, padded under 256 B to a 16)
                err = "expert layout: layer " + std::to_string(l) + ": the EXL3 roles make " + std::to_string(at) +
                      " B, the line says " + std::to_string(blob);
                return false;
            }
            f.bytes = blob;
            f.up_off = (size_t) rg[1];          // (the assembled offsets of up and down, for code that asks)
            f.down_off = (size_t) (rg[1] + rg[3]);
        }
        if (f.bytes != blob) {
            err = "expert layout: layer " + std::to_string(l) + " blob is " + std::to_string(blob) +
                  " B but its formats make " + std::to_string(f.bytes);
            return false;
        }
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = off;
        L.bytes[(size_t) l] = blob;
        if (blob > L.max_blob) L.max_blob = blob;
    }
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (L.offset[(size_t) l] != at) {
            err = "expert layout: layer " + std::to_string(l) + " is missing or not contiguous";
            return false;
        }
        at += L.bytes[(size_t) l] * (uint64_t) L.n_expert;
    }
    L.total = at;
    // v8: an EXL3 pack is EXL3 in every layer (the roles make the table's last columns; the regions themselves
    // are in the `experts.idx` section, expert_layout_load_index).
    if (!L.role_at.empty())
        for (int64_t l = 0; l < n_layers; ++l)
            if (!L.fmt[(size_t) l].exl3) {
                err = "expert layout: an EXL3 pack must be EXL3 in every layer (layer " + std::to_string(l) + ")";
                return false;
            }
    g_layout = L;
    return true;
}

bool expert_layout_load_index(const std::string& text, std::string& err) {
    ExpertLayout L = g_layout;
    if (L.role_at.empty()) {
        err = "experts.idx: the expert layout is not EXL3 (an experts.idx section belongs to a v8 pack only)";
        return false;
    }
    const int64_t n_layers = L.n_layers;
    L.ext_paths.clear();   // the table stands on its own: a reload sees the files its own text names
    L.ext_off.assign((size_t) (n_layers * L.n_expert), ~0ull);
    L.ext_file.assign((size_t) (n_layers * L.n_expert), 0);
    std::istringstream in(text);
    std::string ln;
    while (std::getline(in, ln)) {
        if (ln.empty() || ln[0] == '#') continue;
        std::istringstream is(ln);
        if (ln[0] == 's') {   // `s i size header_len crc32(first 64 KiB) path` - one safetensors shard
            char c;
            unsigned long long i = 0, size = 0, hl = 0;
            std::string crc, path;
            if (!(is >> c >> i >> size >> hl >> crc) || i != L.ext_paths.size()) {
                err = "experts.idx: bad line " + ln;
                return false;
            }
            std::getline(is >> std::ws, path);
            std::ifstream f(path, std::ios::binary);
            uint64_t got_hl = 0;
            f.seekg(0, std::ios::end);
            const uint64_t got_size = f ? (uint64_t) f.tellg() : 0;
            f.seekg(0);
            if (!f || got_size != size || !f.read((char*) &got_hl, 8) || got_hl != hl) {
                err = "experts.idx: " + path + " is missing or not the file the pack was made from (size / header)";
                return false;
            }
            L.ext_paths.push_back(path);
            continue;
        }
        long long l = -1, e = -1, fi = -1;   // `l e shard abs_offset` - one expert's region
        unsigned long long off = 0;
        if (!(is >> l >> e >> fi >> off) || l < 0 || l >= n_layers || e < 0 || e >= L.n_expert || fi < 0 ||
            fi >= (long long) L.ext_paths.size()) {
            err = "experts.idx: bad line " + ln;
            return false;
        }
        L.ext_off[(size_t) (l * L.n_expert + e)] = off;
        L.ext_file[(size_t) (l * L.n_expert + e)] = (uint16_t) fi;
    }
    for (size_t i = 0; i < L.ext_off.size(); ++i)
        if (L.ext_off[i] == ~0ull) {
            err = "experts.idx: expert " + std::to_string(i % L.n_expert) + " of layer " +
                  std::to_string(i / L.n_expert) + " is missing";
            return false;
        }
    g_layout = L;
    return true;
}

}  // namespace basalt::kernels::cpu
