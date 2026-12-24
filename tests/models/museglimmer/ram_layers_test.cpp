// tests/models/museglimmer/ram_layers_test.cpp - the layers copied from RAM (--ple-io ram) compute what the layers on the card
// do: one conversation run with few and with many layers in RAM gives the same logits bits after a prompt over several
// chunks, after windows run direct, captured and replayed, and the same picks from the drafter's tree windows; and so
// does a run whose layers move onto the card and off it between its windows, as the KV pool's room changes. In each run a
// prompt's last rows read in the first decode window (ModelSession::first_window_rows) give the logits bits and the
// sampled pick they give in a pass of their own. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK), a GPU and the page-locked RAM for the layers; exits 77 without
// a pack or a GPU.
#include "models/museglimmer/adapter.hpp"

#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

int32_t token_at(int64_t i) { return 1000 + (int32_t) ((i * 7919) % 100000); }

struct Outcome {
    std::vector<std::vector<float>> logits;
    std::vector<int32_t> picks;
    uint64_t host = 0;            // bytes of the layers copied each pass, after the prompt
    std::vector<uint64_t> moved;  // ... after each move of a run with `moves`
};

uint64_t host_bytes(const model::ModelSession& s) {
    const std::string info = s.info_words(), key = "host_weight_bytes=";
    const size_t at = info.find(key);
    return at == std::string::npos ? 0 : std::strtoull(info.c_str() + at + key.size(), nullptr, 10);
}

Outcome run(const std::string& pack, int reserve_mib, int context, bool moves) {
    constexpr int kPrompt = 4500;
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = context;
    req.sessions = 1;
    req.kv = "nvfp4";
    req.draft = true;
    req.spec = 16;
    req.ple_io = "ram";
    req.vram_reserve_given = true;
    req.vram_reserve_mib = reserve_mib;
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    const size_t nv = (size_t) started.model->desc().n_vocab;
    Outcome out;
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = p.total_tokens = kPrompt - 1;
    need(s.prefill_chunk(p), "prefill");
    out.host = host_bytes(s);
    // the whole context backed takes the pool from the layers; trimmed, they take it back
    const auto move = [&](int64_t at) {
        if (!moves) return;
        if (out.moved.size() % 2 == 0) need(s.kv_back(context), "kv_back");
        else s.kv_trim(at), s.kv_room_take();
        out.moved.push_back(host_bytes(s));
    };
    {   // the prompt's end: six rows, the reply's first pick drawn after the last
        std::vector<int32_t> end(6), rows(6);
        for (int i = 0; i < 6; ++i) end[(size_t) i] = token_at(7000 + i);
        basalt::kernels::SamplerParams sp;
        sp.greedy = false, sp.temperature = 1.7f, sp.seed = 11;
        std::vector<float> apart(nv), together(nv);
        int32_t one = -1, last = -1;
        model::PrefillRequest q;
        q.tokens = end.data(), q.n_tokens = q.total_tokens = 5, q.pos = kPrompt - 1;
        need(s.prefill_chunk(q), "the end's rows");
        model::DecodeRequest d;
        d.tokens = &end[5], d.n_tokens = 1, d.pos = kPrompt + 4, d.next_token = &one, d.logits = apart.data(), d.sampling = &sp;
        need(s.decode_window(d), "the last row");
        d.tokens = end.data(), d.n_tokens = 6, d.pos = kPrompt - 1, d.next_token = &last, d.logits = together.data();
        need(s.decode_window(d), "the end in one window");
        check(6 <= s.first_window_rows() && apart == together && one == last, "a prompt's end in the first window: the same logits bits and pick");
        sp.counter = (uint64_t) 0 - 5;   // every row's pick, the last one's the first draw
        d.next_token = nullptr, d.logits = nullptr, d.row_tokens = rows.data();
        need(s.decode_window(d), "the end in one window, every row's pick");
        check(rows[5] == one, "... and the same pick from a window that picks for every row");
    }
    // one-row windows: the shape's first runs direct, its second is captured, the later ones replay
    int32_t tok = prompt.back();
    int64_t pos = kPrompt - 1;
    for (int i = 0; i < 5; ++i) {
        out.logits.emplace_back(nv);
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos++, r.next_token = &next, r.logits = out.logits.back().data();
        need(s.decode_window(r), "window");
        if (i >= 2) move(pos);
        out.picks.push_back(tok = next);
    }
    // the drafter's tree windows: every pick, and the kept paths' lengths
    for (int i = 0; i < 6; ++i) {
        int32_t ids[32] = {}, picks[32] = {};
        float conf[32] = {};
        int nd = 0, kept = -1;
        need(s.draft_begin(tok, pos, 15), "draft_begin");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end");
        std::vector<int32_t> row{tok};
        row.insert(row.end(), ids, ids + nd);
        out.logits.emplace_back(nv);
        model::DecodeRequest r;
        r.tokens = row.data(), r.n_tokens = (int) row.size(), r.pos = pos, r.row_tokens = picks, r.tree_accepted = &kept;
        r.logits = out.logits.back().data();
        need(s.decode_window(r), "tree window");
        if (kept < 0)   // the tree was a chain: a plain window
            for (kept = 0; kept < nd && row[(size_t) kept + 1] == picks[kept];) ++kept;
        out.picks.push_back(nd);
        out.picks.insert(out.picks.end(), picks, picks + kept + 1);
        tok = picks[kept];
        pos += kept + 1;
        move(pos);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 1;
    const int free_mib = (int) (free_b >> 20);
    const Outcome few = run(pack, std::max(512, free_mib - 14 * 1024), 16384, false);
    const Outcome many = run(pack, std::max(3584, free_mib - 11 * 1024), 16384, false);
    const Outcome moved = run(pack, std::max(512, free_mib - 14 * 1024), 393216, true);
    check(few.host > 0 && many.host > few.host, "both starts keep layers in RAM, the second more of them (" +
          std::to_string(few.host >> 20) + " and " + std::to_string(many.host >> 20) + " MiB)");
    bool swings = moved.moved.size() == 9;
    for (size_t i = 1; i < moved.moved.size(); ++i) swings = swings && (i % 2 == 1) == (moved.moved[i] < moved.moved[i - 1]);
    check(swings, "the whole context sends layers to RAM and its trim brings them back (" + std::to_string(moved.host >> 20) + " MiB and " +
          std::to_string(moved.moved.empty() ? 0 : moved.moved[0] >> 20) + " MiB copied)");
    for (const auto& [o, name] : {std::pair<const Outcome*, std::string>{&many, "more layers in RAM"}, {&moved, "layers moving"}}) {
        check(few.picks == o->picks, name + ": the same picks and kept drafts (" + std::to_string(few.picks.size()) + ")");
        for (size_t i = 0; i < few.logits.size(); ++i)
            check(few.logits[i] == o->logits[i], name + ": " + (i < 5 ? "one-row window " : "tree window ") + std::to_string(i) + ", the same logits bits");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
