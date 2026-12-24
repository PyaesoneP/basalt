// src/models/mistral5/run.cpp - a Mistral 5 engine's start and its generate mode: the prompt's tokens (--tokens) read,
// then up to --max-new tokens drawn, each printed as its id to stdout, the speeds to the log.
#include "models/mistral5/run.hpp"

#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/serve/runtime.hpp"
#include "models/mistral5/session_internal.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

namespace basalt::models::mistral5 {

int run_model(program::CommonOptions& o, const model::ModelAdapter::PreTokenizer& pre) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    Mistral5Model m;
    std::string err;
    bool refused = false;
    if (!m.load(o, err, refused)) {
        basalt::log::error("basalt mistral5", "%s", err.c_str());
        return 2;
    }
    Session s(m);
    if (!s.init(err)) {
        basalt::log::error("basalt mistral5", "the session: %s", err.c_str());
        return 2;
    }
    const auto t1 = clock::now();
    basalt::log::info("basalt mistral5", "started in %.1f s", std::chrono::duration<double>(t1 - t0).count());
    if (o.serve) return serve(o, m, s, pre);
    if (o.tokens.empty()) {
        basalt::log::error("basalt mistral5", "no prompt: give --tokens or --tokens-file");
        return 2;
    }
    std::vector<int32_t> toks(o.tokens.begin(), o.tokens.end());
    const int n_prompt = (int) toks.size();
    if (n_prompt > 1) {
        model::PrefillRequest pr;
        pr.tokens = toks.data();
        pr.n_tokens = n_prompt - 1;
        pr.pos = 0;
        pr.total_tokens = n_prompt - 1;
        if (model::Result r = s.prefill_chunk(pr); !r.ok()) {
            basalt::log::error("basalt mistral5", "%s", r.message.c_str());
            return 2;
        }
    }
    const auto t2 = clock::now();
    int32_t tok = toks.back();
    int64_t pos = n_prompt - 1;
    int produced = 0;
    auto t3 = t2;
    Experts::Clock c0;
    for (; produced < o.max_new && pos < m.context(); ++produced) {
        int32_t next = 0;
        model::DecodeRequest dr;
        dr.tokens = &tok;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &next;
        if (model::Result r = s.decode_window(dr); !r.ok()) {
            basalt::log::error("basalt mistral5", "%s", r.message.c_str());
            return 2;
        }
        if (produced == 0) {
            t3 = clock::now();
            c0 = m.experts()->clock();
        }
        std::printf("%d ", next);
        std::fflush(stdout);
        tok = next;
        ++pos;
        bool eos = false;
        for (int64_t e : o.eos_ids) eos = eos || e == next;
        if (eos && o.stop_eos) {
            ++produced;
            break;
        }
    }
    std::printf("\n");
    const auto t4 = clock::now();
    const double pp = std::chrono::duration<double>(t2 - t1).count();
    const double dec = std::chrono::duration<double>(t4 - t3).count();
    basalt::log::info("basalt mistral5", "prompt %d tokens in %.2f s (%.1f tok/s); %d tokens drawn, %.2f tok/s after the first",
                      n_prompt, pp, (n_prompt - 1) / std::max(pp, 1e-9), produced,
                      produced > 1 ? (produced - 1) / std::max(dec, 1e-9) : 0.0);
    const Experts& ex = *m.experts();
    if (produced > 1) {   // the CPU side per token after the first (one token a window without --spec)
        const Experts::Clock c1 = ex.clock();
        const double n = produced - 1;
        basalt::log::info("basalt mistral5", "decode per token: %.1f ms = CPU read-wait %.1f + pool %.1f (+ the card's "
                          "work beside); %.1f MB and %.1f blobs read from the pack, %.1f from the RAM tier",
                          1000.0 * dec / n, (c1.read_ms - c0.read_ms) / n, (c1.pool_ms - c0.pool_ms) / n,
                          (c1.file_mb - c0.file_mb) / n, (double) (c1.file_blobs - c0.file_blobs) / n,
                          (double) (c1.ram_blobs - c0.ram_blobs) / n);
    }
    const int64_t card = ex.card_pairs(), cpu = ex.cpu_pairs(), staged = ex.stage_pairs();
    basalt::log::info("basalt mistral5", "decode's expert pairs: %lld on the card (%lld staged), %lld on the CPU "
                      "(%.1f%% on the card)", (long long) (card + staged), (long long) staged, (long long) cpu,
                      100.0 * (card + staged) / std::max<double>(1.0, (double) (card + staged + cpu)));
    m.experts()->save_profile("the run's end");
    return 0;
}

}  // namespace basalt::models::mistral5
