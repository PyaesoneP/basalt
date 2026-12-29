// tests/program/gpu_select_test.cpp - the gpu setting over fake card tables: parsing, every error text, the choice, the
// --gpu-plan line, and the CUDA view it leaves.
#include "basalt/program/gpu_select.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/platform/process.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace basalt::program;

// the capability this build is for: a "Blackwell" card of the tests is one of it
static const int kOursMinor = basalt::core::kCudaCCMinor;
static const std::string kOurs = basalt::core::cuda_cc_name();

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CHECK_STR(got, want)                                                                         \
    do {                                                                                             \
        const std::string g_ = (got);                                                                \
        const std::string w_ = (want);                                                               \
        if (g_ != w_) { std::printf("FAIL %s:%d: got \"%s\" want \"%s\"\n", __FILE__, __LINE__, g_.c_str(), w_.c_str()); ++g_fail; } \
    } while (0)

static GpuCard card(int smi, const char* name, int major, int minor) {
    GpuCard c;
    c.token = std::to_string(smi);
    c.smi = smi;
    c.name = name;
    c.cc_major = major;
    c.cc_minor = minor;
    return c;
}

int main() {
    const std::vector<GpuCard> two = {card(0, "RTX 5090", 12, kOursMinor), card(1, "RTX 5060 Ti", 12, kOursMinor)};
    // One card's number; anything else gets the one error.
    CHECK(choose_gpu("0", two).card == 0 && choose_gpu(" 1 ", two).card == 1);
    CHECK(choose_gpu("1", two).warning.empty() && choose_gpu("1", two).error.empty());
    for (const char* bad : {"auto", "all", "x", "0,1", "0,", "-1"}) {
        const GpuChoice c = choose_gpu(bad, two);
        CHECK(c.card == -1);
        CHECK_STR(c.error, "gpu \"" + std::string(bad) + "\": expected one card's number, like 0; see docs/configuration/gpus.md");
    }
    CHECK_STR(choose_gpu("2", two).error, "gpu 2: 2 GPUs are visible (0-1)");
    CHECK_STR(choose_gpu("1", {two[0]}).error, "gpu 1: 1 GPU is visible (0-0)");
    // Unset: the first card, and one warning that names the others Basalt could use.
    CHECK(choose_gpu("", two).card == 0);
    CHECK_STR(choose_gpu("", two).warning, "GPU 1 (RTX 5060 Ti) unused; gpu picks another card");
    CHECK(choose_gpu("", {two[0]}).warning.empty() && choose_gpu("0", two).warning.empty());
    // A card of another architecture runs nothing, and is not offered.
    {
        const std::vector<GpuCard> v = {card(0, "RTX 4090", 8, 9), card(1, "RTX 5090", 12, kOursMinor)};
        CHECK_STR(choose_gpu("", v).error, "gpu 0: GPU 0 (RTX 4090) is sm_89; this build runs on " + kOurs);
        CHECK(choose_gpu("1", v).card == 1);
        CHECK(choose_gpu("", {v[1], v[0]}).warning.empty());
    }
    // No card list (no management library, no CUDA_VISIBLE_DEVICES): a number passes.
    CHECK(choose_gpu("", {}, false).card == 0 && choose_gpu("3", {}, false).card == 3);
    CHECK_STR(choose_gpu("", {}).error, "gpu: no GPU is visible");
    // The --gpu-plan line.
    CHECK_STR(gpu_plan_json(two, choose_gpu("1", two)),
              "{\"devices\":\"1\",\"cards\":[{\"visible\":1,\"token\":\"1\",\"smi\":1,\"name\":\"RTX 5060 Ti\"}],\"warning\":\"\",\"error\":\"\"}");
    StartPlan plan;
    plan.arch = "qwen4exp";
    plan.model_name = "Qwen3.8-Flash-Next";
    plan.quality_window = 0;
    plan.spec = 8;
    plan.max_context = 8192;
    plan.lossy = "--route-tail-skip";
    CHECK_STR(gpu_plan_json({}, GpuChoice{}, plan),
              "{\"arch\":\"qwen4exp\",\"model\":\"Qwen3.8-Flash-Next\",\"quality_flags\":\"\",\"quality_window\":\"0\","
              "\"lossy\":\"--route-tail-skip\",\"spec\":8,\"max_context\":8192,\"devices\":\"\",\"cards\":[],\"warning\":\"\",\"error\":\"\"}");
    // Under CUDA_VISIBLE_DEVICES the numbers count within its list, and the narrowed view keeps the card's token.
    {
        basalt::platform::set_env("CUDA_VISIBLE_DEVICES", "1,0");
        bool known = false;
        const std::vector<GpuCard> v = visible_gpus(known);
        CHECK(known && v.size() == 2);
        if (v.size() == 2) {
            CHECK_STR(v[0].token, "1");
            CHECK_STR(v[1].token, "0");
            apply_gpu(v, 1);
            const char* now = std::getenv("CUDA_VISIBLE_DEVICES");
            CHECK_STR(now ? now : "", "0");
            const char* order = std::getenv("CUDA_DEVICE_ORDER");
            CHECK_STR(order ? order : "", "PCI_BUS_ID");
        }
        basalt::platform::set_env("CUDA_VISIBLE_DEVICES", "-1");
        CHECK(visible_gpus(known).empty() && known);
    }
    if (g_fail) { std::printf("gpu_select_test: %d failures\n", g_fail); return 1; }
    std::printf("gpu_select_test: ok\n");
    return 0;
}
