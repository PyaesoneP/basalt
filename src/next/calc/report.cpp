// src/next/calc/report.cpp - see report.hpp.
#include "next/calc/report.hpp"

#include "next/data/memory.hpp"

#include <algorithm>
#include <bit>
#include <format>

namespace basalt::next {
namespace {

double a_second(int64_t n, double ms) { return ms > 0 ? 1000.0 * (double) n / ms : 0; }

/// "0-7,16-23" for ascending numbers.
std::string ranges(const std::vector<int>& v) {
    std::string out;
    for (size_t i = 0, j; i < v.size(); i = j + 1) {
        for (j = i; j + 1 < v.size() && v[j + 1] == v[j] + 1;) ++j;
        out += (out.empty() ? "" : ",") + std::to_string(v[i]) + (j > i ? "-" + std::to_string(v[j]) : "");
    }
    return out;
}

}  // namespace

std::string chosen_text(double ram_gib, const std::string& cores, int workers) {
    std::string out;
    const auto add = [&](const std::string& item) { out += (out.empty() ? "" : ", ") + item; };
    if (ram_gib >= 0) add(std::format("resident {:.1f} GB", ram_gib));
    if (!cores.empty()) add("pool-affinity " + cores);
    if (workers > 0) add("pool-workers " + std::to_string(workers));
    return out;
}

std::string memory_line(const ExpertMemory& m, int64_t reserve, uint64_t free) {
    return std::format("VRAM reserve_mib={} expert_slots={} expert_slots_full={} expert_cache_mib={} expert_cache_full_mib={} vram_free_mib={}\n",
                       reserve, m.slots, m.slots_most, m.card / kMiB, m.card_most / kMiB, free / kMiB);
}

std::string start_lines(const EngineFacts& f, const ExpertMemory& m, uint64_t free, const Options& o, const std::vector<int32_t>& ends, bool takes_text,
                        const std::string& version, const std::string& commit, const std::vector<std::vector<int>>& l3) {
    std::string ids, caches;
    for (const int32_t id : ends) ids += (ids.empty() ? "" : ",") + std::to_string(id);
    for (const std::vector<int>& g : l3) caches += (caches.empty() ? "" : ";") + ranges(g);
    return (f.chosen.empty() ? "" : "auto flags: " + f.chosen + "\n") + "INFO logit_bias=" + std::to_string(f.vocab) + " context=" + std::to_string(f.context) + " spec=" + std::to_string(o.spec < 0 ? f.drafts.most + (f.drafts.most > 0) : o.spec) +
           " mtp_max=" + std::to_string(f.drafts.most) + " lookup=" + std::to_string(f.drafts.repeats ? o.suffix_draft : 0) + " engine=" + version + "\n" +
           std::format("INFO expert_slots={} expert_cache_mib={} ram_experts_mib={} vram_free_mib={} vram_elastic=1\n", m.slots, m.card / kMiB, m.ram / kMiB,
                       free / kMiB) +
           (o.batch > 0 ? "INFO batch_slots=" + std::to_string(o.batch) + "\n" : "") + "INFO eos_ids=" + ids + "\n" + (takes_text ? "INFO text_prompt=1\n" : "") +
           "INFO commit=" + commit + (caches.empty() ? "" : " cpu_l3=" + caches) + "\n" +
           (o.lossy.empty() ? "" : "INFO lossy=" + o.lossy + "\n") +
           (f.info.empty() ? "" : "INFO " + f.info + (f.steering.empty() ? "" : " cvec=" + f.steering) + "\n");
}

std::string progress_line(int64_t at, int64_t from, int64_t prompt, double ms) {
    return std::format("PP {} {} {:.0f} {:.1f}\n", at, prompt, ms, a_second(at - from, ms));
}

std::string encoded_line(int count, const Picture& p, double ms) {
    return std::format("ENC OK {} {} {} {:.0f}", count, p.nx, p.ny, ms);
}

std::string done_line(const Report& r) {
    const ExpertUse& e = r.experts;
    return std::format("DONE {} {} {:.1f} {:.1f} {} {} {} {} {} {} {} {} {:.1f} {} {} {}\n", r.made, r.prompt, r.prompt_ms, r.decode_ms,
                       r.finish, r.accepted, r.offered, r.reused, e.card, e.all, e.ram_blobs, e.file_blobs, e.file_mb, r.read,
                       e.offloaded, r.windows);
}

std::string request_text(const Report& r) {
    const bool cancelled = r.finish == "cancel";
    const std::string part = cancelled ? std::format(" of {}", r.prompt - r.reused) : "";
    return std::format("prompt {} tokens = {} reused + {}{} read in {:.0f} ms ({:.1f} tok/s), {} generated in {:.0f} ms ({:.1f} tok/s), "
                       "drafts accepted {} of {}{}, {} checkpoints{}", r.prompt, r.reused, r.read, part, r.prompt_ms,
                       a_second(r.read, r.prompt_ms), r.made, r.decode_ms, a_second(r.made, r.decode_ms), r.accepted, r.offered,
                       r.relaxed > 0 ? std::format(" ({} by --relaxed-drafting)", r.relaxed) : "", r.checkpoints, cancelled ? " (cancelled)" : "");
}

std::string expert_text(const ExpertUse& u) {
    if (u.all <= 0) return {};
    std::string out = std::format("decode expert cache hit rate: {:.1f}% ({} hits / {} lookups)",
                                  100.0 * (double) u.card / (double) u.all, u.card, u.all);
    if (u.offloaded > 0)
        out += std::format("; {} more read by the GPU over PCIe ({:.1f}% of all {} routed)", u.offloaded,
                           100.0 * (double) u.offloaded / (double) (u.all + u.offloaded), u.all + u.offloaded);
    return out;
}

std::string width_text(const std::vector<WidthTally>& by_rows) {
    std::string out;
    for (size_t rows = 1; rows < by_rows.size(); ++rows) {
        const WidthTally& t = by_rows[rows];
        if (t.windows == 0) continue;
        out += std::format("{}{} rows: {}, {:.1f} ms", out.empty() ? "windows of " : "; ", rows, t.windows, t.ms / (double) t.windows);
        if (rows > 1) out += std::format(", {:.0f}% of the drafts kept", 100.0 * (double) t.kept / ((double) t.windows * (double) (rows - 1)));
    }
    return out;
}

std::string reply_line(double temperature, int most) { return std::format("R temp={:g} S={}\n", temperature, most); }

std::string window_line(const WindowTimes& w) {
    return std::format("W {} {} {} {:.3f} {:.3f} {:.3f}\n", w.rows, w.kept, w.repeat ? 1 : 0, w.before, w.run, w.after);
}

std::string hash_line(int64_t pos, const std::vector<float>& logits) {
    uint64_t h = 1469598103934665603ull;   // FNV-1a over the words
    for (const float x : logits) h = (h ^ std::bit_cast<uint32_t>(x)) * 1099511628211ull;
    return std::format("LH -1 {} {:016x}\n", pos, h);
}

ExpertUse used_since(const ExpertUse& now, const ExpertUse& before) {
    return {now.card - before.card, now.all - before.all, now.offloaded - before.offloaded, now.ram_blobs - before.ram_blobs,
            now.file_blobs - before.file_blobs, now.file_mb - before.file_mb};
}

}  // namespace basalt::next
