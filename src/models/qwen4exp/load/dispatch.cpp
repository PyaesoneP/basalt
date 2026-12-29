#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"
#include "basalt/program/expert_spill.hpp"

namespace basalt::models::qwen4exp::generate {

int dispatch(Context& context) {
    auto& o = *context.o;
    auto& ppl_base = *context.ppl_base;
    auto& ppl_out = *context.ppl_out;
    auto& model_file = *context.model_file;
    auto& no_spec = *context.no_spec;
    auto& err = *context.err;
    auto& main_link_gbps = *context.main_link_gbps;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& profile = *context.profile;
    auto& profile_loaded = *context.profile_loaded;
    auto& pf_borrow = *context.pf_borrow;
    auto& wt = *context.wt;
    auto& d_mrope = *context.d_mrope;
    auto& mrope_host = *context.mrope_host;
    auto& cvec_summary = *context.cvec_summary;
    auto& ss = *context.ss;
    auto& main_stream = *context.main_stream;
    auto& main_cs = *context.main_cs;
    auto& ple_table = *context.ple_table;
    auto& vis_enc = *context.vis_enc;
    auto& kv_floor = *context.kv_floor;
    auto& bslot_ss = *context.bslot_ss;
    auto& slot_cap = *context.slot_cap;
    auto& mtp = *context.mtp;
    auto& mtp_on = *context.mtp_on;
    auto& mtp_kv = *context.mtp_kv;
    auto& n_vocab = *context.n_vocab;
    auto& grammar_vocab = *context.grammar_vocab;
    auto& native_head = *context.native_head;
    auto& src = *context.src;
    auto& arena_src = *context.arena_src;
    auto& srcp = *context.srcp;
    auto& xcache = *context.xcache;
    auto& drive = *context.drive;
    auto& host_res = *context.host_res;
    auto& res_put = context.res_put;
    auto& d_res = *context.d_res;
    auto& thits = *context.thits;
    auto& graph_hits = *context.graph_hits;
    auto& auto_lend_pct = *context.auto_lend_pct;
    auto& auto_ceiling = *context.auto_ceiling;
    auto& pool = *context.pool;
    auto& read_cap = context.read_cap;

    // Where the routed experts live, fastest tier first, and a warning when any of them is only in the file (decode
    // reads those from the SSD).  Called once the tiers are final.
    basalt::program::ExpertSpill tier_spill;   // the experts only the file holds, once the tiers are final
    auto report_expert_tiers = [&]() {
        uint64_t b_vram = 0, b_ram = 0, b_top = 0, b_file = 0;
        int64_t n_file = 0;
        const bool ram_ok = srcp == &src && src.ram().complement_ready();
        // the arena holds every expert in RAM (opening it fails when it cannot), so nothing it serves is file-backed
        const bool arena_ok = srcp == &arena_src && arena_src.mapped();
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const uint64_t blob = basalt::kernels::cpu::expert_layout().blob_bytes(l);
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const size_t i = (size_t) (l * g.n_expert + e);
                if (i < host_res.size() && host_res[i] >= 0) b_vram += blob;
                else if (arena_ok) b_ram += blob;
                else if (ram_ok && src.ram().has_resident(l, e)) (src.ram().resident_in_top_up(l, e) ? b_top : b_ram) += blob;
                else {
                    b_file += blob;
                    ++n_file;
                }
            }
        }
        tier_spill = {n_file, g.n_layers * g.n_expert, b_file};
        const double total = (double) (b_vram + b_ram + b_top + b_file);
        if (total <= 0.0) return;
        basalt::core::draft_cum_cpu_mb() = (float) ((double) (b_ram + b_top) / (double) (g.n_layers * g.n_expert) / 1e6);
        constexpr double kGiB = 1073741824.0;
        auto pct = [&](uint64_t b) { return 100.0 * (double) b / total; };
        // RAM is the loaded copy (the bytes the loader reports); the top-up added after the load is shown beside it
        char top[48] = "";
        if (b_top > 0) std::snprintf(top, sizeof top, " + %.1f GiB topped up", (double) b_top / kGiB);
        basalt::log::info("basalt generate", "experts live in VRAM %.1f GiB (%.0f%%), RAM "
                             "%.1f GiB%s (%.0f%%), file (SSD) %.1f GiB (%.0f%%); %.1f GiB in all",
                     (double) b_vram / kGiB, pct(b_vram), (double) b_ram / kGiB, top,
                     pct(b_ram + b_top), (double) b_file / kGiB, pct(b_file), total / kGiB);
        std::string levers = ", or a smaller quant";
        if (!o.resident_cpu_experts) levers += ", --resident-experts";
        if (o.batch > 1) levers += ", fewer --parallel slots";
        basalt::program::warn_spill(tier_spill, levers);
    };
    if (!o.serve) report_expert_tiers();
    if (o.serve) {
        basalt::models::qwen4exp::serve::Context context{
            .o = o,
            .ppl_base = ppl_base,
            .ppl_out = ppl_out,
            .model_file = model_file,
            .no_spec = no_spec,
            .err = err,
            .main_link_gbps = main_link_gbps,
            .g = g,
            .K = K,
            .profile = profile,
            .profile_loaded = profile_loaded,
            .pf_borrow = pf_borrow,
            .wt = wt,
            .d_mrope = d_mrope,
            .mrope_host = mrope_host,
            .cvec_summary = cvec_summary,
            .ss = ss,
            .main_stream = main_stream,
            .main_cs = main_cs,
            .ple_table = ple_table,
            .vis_enc = vis_enc,
            .kv_floor = kv_floor,
            .bslot_ss = bslot_ss,
            .slot_cap = slot_cap,
            .mtp = mtp,
            .mtp_on = mtp_on,
            .mtp_kv = mtp_kv,
            .n_vocab = n_vocab,
            .grammar_vocab = grammar_vocab,
            .native_head = native_head,
            .src = src,
            .srcp = srcp,
            .xcache = xcache,
            .drive = drive,
            .host_res = host_res,
            .res_put = res_put,
            .d_res = d_res,
            .thits = thits,
            .graph_hits = graph_hits,
            .auto_lend_pct = auto_lend_pct,
            .auto_ceiling = auto_ceiling,
            .pool = pool,
            .read_cap = read_cap,
            .tier_spill = tier_spill,
            .report_expert_tiers = report_expert_tiers,
        };
        return basalt::models::qwen4exp::serve::run(context);
    }


    return prefill(context);
}

}
