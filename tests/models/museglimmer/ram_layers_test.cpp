// tests/models/museglimmer/ram_layers_test.cpp - the layers copied from RAM (--ple-io ram) compute what the layers on the card
// do: one conversation run with few and with many layers in RAM gives the same logits bits after a prompt over several
// chunks, after windows run direct, captured and replayed, and the same picks from the drafter's tree windows. Needs a
// Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK), a GPU and the page-locked RAM for the layers; exits 77 without
// a pack or a GPU.
#include "models/museglimmer/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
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
    uint64_t host = 0;   // bytes of the layers in RAM
};

uint64_t host_bytes(const model::ModelSession& s) {
    const std::string info = s.info_words(), key = "host_weight_bytes=";
    const size_t at = info.find(key);
    return at == std::string::npos ? 0 : std::strtoull(info.c_str() + at + key.size(), nullptr, 10);
}

Outcome run(const std::string& pack, int reserve_mib) {
    constexpr int kPrompt = 4500;
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 16384;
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
    out.host = host_bytes(s);
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = p.total_tokens = kPrompt - 1;
    need(s.prefill_chunk(p), "prefill");
    // one-row windows: the shape's first runs direct, its second is captured, the later ones replay
    int32_t tok = prompt.back();
    int64_t pos = kPrompt - 1;
    for (int i = 0; i < 5; ++i) {
        out.logits.emplace_back(nv);
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos++, r.next_token = &next, r.logits = out.logits.back().data();
        need(s.decode_window(r), "window");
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
    const Outcome few = run(pack, std::max(512, free_mib - 14 * 1024)), many = run(pack, std::max(3584, free_mib - 11 * 1024));
    check(few.host > 0 && many.host > few.host, "both starts keep layers in RAM, the second more of them (" +
          std::to_string(few.host >> 20) + " and " + std::to_string(many.host >> 20) + " MiB)");
    check(few.picks == many.picks, "the same picks and kept drafts (" + std::to_string(few.picks.size()) + ")");
    for (size_t i = 0; i < few.logits.size(); ++i)
        check(few.logits[i] == many.logits[i], (i < 5 ? "one-row window " : "tree window ") + std::to_string(i) + ": the same logits bits");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
