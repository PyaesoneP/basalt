// tests/exl3/exl3_pool_test.cpp - the CPU pool's band-cut tasks on an EXL3 expert.
//
//     build/exl3_pool_test [--bench]
//
// The pool cuts a layer's experts into row parts and hands them to the workers.  An EXL3 layer's parts are whole
// 128-row bands (NativeFmt::row_unit), so no two parts compute one band twice; whatever the cut, every output row
// must be bitwise what one thread computes alone.  This builds synthetic EXL3 experts in the pack's order (a role is
// suh, svh, mul1, trellis; the blob is [gate | up | down]) at Flash-Next's expert geometry and compares the pool's
// rows with a serial run of the same kernels: several expert counts (past kMaxSplitMulti's batch), 1 to MAXT tokens
// each, several worker counts, one list and the grouped cut.  `--bench` prints the time and rate of one decode-sized
// layer.
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/exl3_expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;
constexpr int kType = 162;   // EXL3_1 (1 bit a weight); one type for gate/up/down, H and FF on whole 128s
constexpr uint64_t kMul1Bytes = 256;

struct Expert {
    std::vector<uint8_t> blob;
    cpu::NativeFmt f;
};

Expert make_expert(uint64_t seed) {
    std::mt19937_64 rng(seed);
    Expert e;
    std::string err;
    if (!cpu::native_fmt(kType, kType, H, FF, e.f, err)) {
        std::printf("native_fmt: %s\n", err.c_str());
        std::exit(1);
    }
    if (!e.f.exl3 || e.f.row_unit != 128) {
        std::printf("native_fmt did not answer an EXL3 pair with 128-row bands\n");
        std::exit(1);
    }
    // a role is suh, svh, mul1, trellis as the checkpoint lays them down; the blob is [gate | up | down]
    for (int r = 0; r < 3; ++r) {
        const int k = r < 2 ? H : FF, n = r < 2 ? FF : H;
        const size_t suh = e.blob.size();
        e.blob.resize(suh + (size_t) k * 2);
        for (int i = 0; i < k; ++i) {   // small positive FP16 scales
            const uint16_t h = (uint16_t) (0x3800 | (rng() & 0x3ff));
            std::memcpy(e.blob.data() + suh + (size_t) i * 2, &h, 2);
        }
        const size_t svh = e.blob.size();
        e.blob.resize(svh + (size_t) n * 2);
        for (int i = 0; i < n; ++i) {
            const uint16_t h = (uint16_t) (0x3800 | (rng() & 0x3ff));
            std::memcpy(e.blob.data() + svh + (size_t) i * 2, &h, 2);
        }
        const size_t mul1 = e.blob.size();
        e.blob.resize(mul1 + kMul1Bytes);   // the codebook multiplier: the CPU lane reads the affine form, not it
        for (uint64_t i = 0; i < kMul1Bytes; i += 8) {
            const uint64_t v = rng();
            std::memcpy(e.blob.data() + mul1 + i, &v, 8);
        }
        const size_t tr = e.blob.size();
        const size_t tr_bytes = (size_t) (k / 16) * (size_t) (n / 16) * 16u * (size_t) (kType - 160);
        e.blob.resize(tr + tr_bytes);
        for (size_t i = 0; i < tr_bytes; i += 8) {   // any trellis state is a valid weight
            const uint64_t v = rng();
            std::memcpy(e.blob.data() + tr + i, &v, 8);
        }
        e.f.x3_suh[r] = suh, e.f.x3_svh[r] = svh, e.f.x3_tr[r] = tr;
        if (r == 0) e.f.up_off = e.blob.size();   // gate's role bytes: where up starts in the assembled blob
        if (r == 1) e.f.down_off = e.blob.size();
    }
    e.f.bytes = e.blob.size();
    return e;
}

// One expert for `nt` tokens on one thread: the definition of the right answer.
void serial_expert(const Expert& e, const std::vector<std::vector<uint8_t>>& nact, int nt, float* const* out) {
    std::vector<float> ff((size_t) nt * FF);
    std::vector<float*> ffp((size_t) nt);
    std::vector<const void*> act((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        ffp[(size_t) t] = ff.data() + (size_t) t * FF;
        act[(size_t) t] = nact[(size_t) t].data();
    }
    cpu::native_gu_rows(e.f, e.blob.data(), act.data(), nt, ffp.data(), 0, FF);
    std::vector<std::vector<uint8_t>> hq((size_t) nt, std::vector<uint8_t>(cpu::kNativeHBytes));
    std::vector<const void*> hp((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        cpu::native_quant_h(e.f, ffp[(size_t) t], hq[(size_t) t].data());
        hp[(size_t) t] = hq[(size_t) t].data();
    }
    cpu::native_down_rows(e.f, e.blob.data(), hp.data(), nt, out, 0, H);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!cpu::cpu_avx2_ok()) {
        std::printf("exl3_pool_test SKIPPED: this CPU lacks AVX2\n");
        return 77;
    }
    if (!cpu::exl3_cpu_available()) {
        std::printf("exl3_pool_test SKIPPED: built without BASALT_EXL3\n");
        return 77;
    }
    std::vector<Expert> experts;
    for (int b = 0; b < 4; ++b) experts.push_back(make_expert(1000 + (uint64_t) b));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<float>> x((size_t) MAXT, std::vector<float>(H));
    std::vector<std::vector<uint8_t>> nact((size_t) MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    for (int t = 0; t < MAXT; ++t) {
        for (float& v : x[(size_t) t]) v = nd(rng);
        cpu::native_quant_act(experts[0].f, x[(size_t) t].data(), nact[(size_t) t].data());
    }

    const int hw = (int) std::thread::hardware_concurrency();
    const int W = std::max(3, std::min(15, hw - 1));
    cpu::ExpertPool pool(W);
    const float kSentinel = -1.2345e30f;
    auto check = [&](const char* cut, bool overlap) {
        int checked = 0, bad = 0;
        for (int n : {1, 2, 3, 7, 97}) {
            std::vector<int> nts((size_t) n), idx((size_t) n);
            for (int e = 0; e < n; ++e) {
                nts[(size_t) e] = 1 + (int) (rng() % MAXT);
                idx[(size_t) e] = (int) (rng() % experts.size());
            }
            std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H));
            for (int e = 0; e < n; ++e) {
                float* o[MAXT];
                for (int t = 0; t < nts[(size_t) e]; ++t) o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                serial_expert(experts[(size_t) idx[(size_t) e]], nact, nts[(size_t) e], o);
            }
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            std::vector<std::vector<float>> got((size_t) n * MAXT, std::vector<float>(H));
            for (int k : {W, 1, 2, std::max(1, W / 2), W}) {
                pool.set_active_workers(k);
                for (auto& v : got) std::fill(v.begin(), v.end(), kSentinel);
                for (int e = 0; e < n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                    j.blob = experts[(size_t) idx[(size_t) e]].blob.data();
                    j.nt = nts[(size_t) e];
                    for (int t = 0; t < j.nt; ++t) {
                        j.nact[(size_t) t] = nact[(size_t) t].data();
                        j.out[(size_t) t] = got[(size_t) e * MAXT + (size_t) t].data();
                    }
                }
                if (overlap) {   // the engine's decode call: start publishes the batch, finish joins it
                    pool.start_split_multi_native(experts[0].f, jobs.data(), n);
                    pool.finish_split_multi_native();
                } else {
                    pool.run_split_multi_native(experts[0].f, jobs.data(), n);
                }
                ++checked;
                bool ok = true;
                for (int e = 0; e < n && ok; ++e)
                    for (int t = 0; t < nts[(size_t) e]; ++t)
                        if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(),
                                        (size_t) H * sizeof(float)) != 0) {
                            std::printf("MISMATCH (%s): %d experts, active workers %d, expert %d token %d\n", cut, n, k, e, t);
                            ok = false;
                            break;
                        }
                if (!ok) ++bad;
            }
            pool.set_active_workers(W);
        }
        std::printf("exl3_pool_test: %s: %d runs, %d mismatches\n", cut, checked, bad);
        return bad;
    };
    int bad = check("one list", false);

    // a decode layer of 15 experts, 2 tokens each, at a few worker counts (the parts' cut moves with them); then the
    // experts read late, alone or a few together, at every worker
    const auto time_layer = [&](int n, std::initializer_list<int> worker_counts, int reps) {
        const int nt = 2;
        std::vector<std::vector<float>> got((size_t) n * nt, std::vector<float>(H));
        std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
        uint64_t bytes = 0;
        for (int e = 0; e < n; ++e) bytes += experts[(size_t) (e % (int) experts.size())].blob.size();
        for (int wk : worker_counts) {
            pool.set_active_workers(wk);
            std::vector<double> us;
            for (int r = 0; r < reps; ++r) {
                for (int e = 0; e < n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                    j.blob = experts[(size_t) ((r + e) % (int) experts.size())].blob.data();
                    j.nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        j.nact[(size_t) t] = nact[(size_t) t].data();
                        j.out[(size_t) t] = got[(size_t) e * nt + (size_t) t].data();
                    }
                }
                const double t0 = now_ms();
                pool.run_split_multi_native(experts[0].f, jobs.data(), n);
                us.push_back((now_ms() - t0) * 1e3);
            }
            std::sort(us.begin(), us.end());
            const double med = us[us.size() / 2];
            std::printf("  %d experts x %d tokens, %d workers + host: median %.1f us (%.1f GB/s over the experts' bytes)\n", n, nt,
                        wk, med, med > 0 ? (double) bytes / med / 1e3 : 0.0);
        }
        pool.set_active_workers(W);
    };
    if (bench) {
        time_layer(15, {2, 4, 8, W}, 50);
        for (int n : {1, 2, 4, 8, 12}) time_layer(n, {W}, 400);
    }
    // The grouped cut (split_by_groups, mode 9): a worker takes its L3 group's band range first.  Most machines report
    // one L3 group; split its processors in half so the path runs here too (the pinning may be refused: then it is
    // skipped).
    std::vector<std::vector<int>> groups = basalt::platform::cpu_l3_groups();
    if (groups.size() == 1 && groups[0].size() >= 2) {
        const size_t half = groups[0].size() / 2;
        groups = {std::vector<int>(groups[0].begin(), groups[0].begin() + (std::ptrdiff_t) half),
                  std::vector<int>(groups[0].begin() + (std::ptrdiff_t) half, groups[0].end())};
    }
    if (groups.size() >= 2 && pool.split_by_groups(groups)) {
        bad += check("grouped cut", true);   // start/finish: the grouped batch (mode 9)
    } else {
        std::printf("exl3_pool_test: no grouped cut on this machine\n");
    }
    return bad == 0 ? 0 : 1;
}
