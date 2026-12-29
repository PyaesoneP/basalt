// src/program/gpu_select.cpp - see gpu_select.hpp.
#include "basalt/program/gpu_select.hpp"

#include "basalt/core/cuda_cc.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/process.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::program {

namespace {

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= s.size()) {
        size_t end = s.find(',', at);
        if (end == std::string::npos) end = s.size();
        out.push_back(trim(s.substr(at, end - at)));
        at = end + 1;
    }
    return out;
}

bool all_digits(const std::string& s) {
    if (s.empty() || s.size() > 4) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

std::string short_name(std::string n) {
    for (const char* v : {"NVIDIA ", "GeForce "})
        if (n.rfind(v, 0) == 0) n.erase(0, std::strlen(v));
    return n;
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char) c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}

// The management library's view of every card, in nvidia-smi order.
struct NvmlCards {
    std::vector<GpuCard> cards;       // token = the nvidia-smi number
    std::vector<std::string> uuids;
    bool ok = false;
};

NvmlCards read_nvml() {
    NvmlCards out;
    const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    if (!lib) return out;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto count = lib.sym<int (*)(unsigned*)>("nvmlDeviceGetCount_v2");
    const auto handle = lib.sym<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
    const auto name = lib.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetName");
    const auto uuid = lib.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetUUID");
    const auto cc = lib.sym<int (*)(void*, int*, int*)>("nvmlDeviceGetCudaComputeCapability");
    if (!init || !count || !handle || init() != 0) return out;
    unsigned n = 0;
    if (count(&n) == 0) {
        for (unsigned i = 0; i < n; ++i) {
            GpuCard c;
            c.token = std::to_string(i);
            c.smi = (int) i;
            std::string id;
            void* h = nullptr;
            if (handle(i, &h) == 0) {
                char b[128] = {0};
                if (name && name(h, b, sizeof b) == 0) c.name = short_name(b);
                char u[96] = {0};
                if (uuid && uuid(h, u, sizeof u) == 0) id = u;
                int ma = 0, mi = 0;
                if (cc && cc(h, &ma, &mi) == 0) { c.cc_major = ma; c.cc_minor = mi; }
            }
            out.cards.push_back(c);
            out.uuids.push_back(id);
        }
        out.ok = true;
    }
    if (shut) shut();
    return out;
}

}  // namespace

bool gpu_supported(const GpuCard& c) { return c.cc_major == 0 || core::cuda_cc_is_ours(c.cc_major, c.cc_minor); }

std::string gpu_label(const std::vector<GpuCard>& visible, int index) {
    std::string s = "GPU " + std::to_string(index);
    if (index >= 0 && (size_t) index < visible.size() && !visible[(size_t) index].name.empty())
        s += " (" + visible[(size_t) index].name + ")";
    return s;
}

GpuChoice choose_gpu(const std::string& text, const std::vector<GpuCard>& visible, bool known) {
    const int n = (int) visible.size();
    const std::string t = trim(text);
    const auto refuse = [](const std::string& why) { return GpuChoice{-1, {}, why}; };
    if (!t.empty() && !all_digits(t))
        return refuse("gpu \"" + t + "\": expected one card's number, like 0; see docs/configuration/gpus.md");
    const int card = t.empty() ? 0 : std::atoi(t.c_str());
    if (known && n == 0) return refuse("gpu: no GPU is visible");
    if (known && card >= n)
        return refuse("gpu " + t + ": " + std::to_string(n) + (n == 1 ? " GPU is" : " GPUs are") + " visible (0-" + std::to_string(n - 1) + ")");
    if (known && !gpu_supported(visible[(size_t) card])) {
        const GpuCard& c = visible[(size_t) card];
        return refuse("gpu " + std::to_string(card) + ": " + gpu_label(visible, card) + " is sm_" + std::to_string(c.cc_major) +
                      std::to_string(c.cc_minor) + "; this build runs on " + core::cuda_cc_name());
    }
    GpuChoice choice;
    choice.card = card;
    std::string others;
    for (int i = 1; t.empty() && i < n; ++i)
        if (gpu_supported(visible[(size_t) i])) others += (others.empty() ? "" : ", ") + gpu_label(visible, i);
    if (!others.empty()) choice.warning = others + " unused; gpu picks another card";
    return choice;
}

std::vector<GpuCard> visible_gpus(bool& known) {
    const NvmlCards nv = read_nvml();
    const char* env = std::getenv("CUDA_VISIBLE_DEVICES");
    if (env == nullptr) {
        known = nv.ok;
        return nv.cards;
    }
    known = true;
    std::vector<GpuCard> out;
    // CUDA reads the list up to the first entry it cannot use; "-1" or an empty list hides every card
    for (const std::string& w : split_commas(env)) {
        if (w.empty() || w == "-1") break;
        GpuCard c;
        c.token = w;
        if (all_digits(w)) {
            const size_t i = (size_t) std::atoi(w.c_str());
            if (i < nv.cards.size()) c = nv.cards[i];
            else c.smi = (int) i;
            c.token = w;
        } else {
            for (size_t i = 0; i < nv.uuids.size(); ++i)
                if (!nv.uuids[i].empty() && nv.uuids[i].rfind(w, 0) == 0) {
                    c = nv.cards[i];
                    c.token = w;
                    break;
                }
        }
        out.push_back(c);
    }
    return out;
}

namespace {
// the card at `index`; one that is not listed is known by its number alone
GpuCard card_at(const std::vector<GpuCard>& visible, int index) {
    if (index >= 0 && (size_t) index < visible.size()) return visible[(size_t) index];
    GpuCard c;
    c.token = std::to_string(index);
    return c;
}
}  // namespace

void apply_gpu(const std::vector<GpuCard>& visible, int index) {
    // numbers are nvidia-smi's, which is the PCI bus order; CUDA's own default order differs
    basalt::platform::set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    basalt::platform::set_env("CUDA_VISIBLE_DEVICES", card_at(visible, index).token);
}

std::string gpu_plan_json(const std::vector<GpuCard>& visible, const GpuChoice& c, const StartPlan& p) {
    std::string out = "{";
    if (!p.arch.empty())
        out += "\"arch\":" + json_str(p.arch) + ",\"model\":" + json_str(p.model_name) + ",\"quality_flags\":" + json_str(p.quality_flags) +
               ",\"quality_window\":\"" + std::to_string(p.quality_window) + "\",\"lossy\":" + json_str(p.lossy) + ",\"spec\":" +
               std::to_string(p.spec) + ",\"max_context\":" + std::to_string(p.max_context) + ",";
    std::string devices, cards;
    if (c.card >= 0) {
        const GpuCard g = card_at(visible, c.card);
        devices = g.token;
        cards = "{\"visible\":" + std::to_string(c.card) + ",\"token\":" + json_str(g.token) + ",\"smi\":" + std::to_string(g.smi) +
                ",\"name\":" + json_str(g.name) + "}";
    }
    return out + "\"devices\":" + json_str(devices) + ",\"cards\":[" + cards + "],\"warning\":" + json_str(c.warning) +
           ",\"error\":" + json_str(c.error) + "}";
}

bool select_gpu(const std::string& text, const char* label, std::string& err) {
    bool known = false;
    const std::vector<GpuCard> visible = visible_gpus(known);
    const GpuChoice c = choose_gpu(text, visible, known);
    if (!c.error.empty()) { err = c.error; return false; }
    if (!c.warning.empty()) basalt::log::warn(label, "%s", c.warning.c_str());
    apply_gpu(visible, c.card);
    return true;
}

}  // namespace basalt::program
