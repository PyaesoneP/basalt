// src/models/mistral5/run.cpp - a Mistral 5 engine's start and its generate mode: the prompt's tokens (--tokens) read,
// then up to --max-new tokens drawn, each printed as its id to stdout, the speeds to the log.
#include "models/mistral5/run.hpp"

#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/session_internal.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

namespace basalt::models::mistral5 {

int run_model(program::CommonOptions& o) {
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
    if (o.serve) {
        basalt::log::error("basalt mistral5", "--serve: the serving loop is not ported yet");
        return 2;
    }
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
        if (produced == 0) t3 = clock::now();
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
    basalt::log::info("basalt mistral5", "expert pairs: %lld on the CPU", (long long) m.experts()->cpu_pairs());
    return 0;
}

}  // namespace basalt::models::mistral5
