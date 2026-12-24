// tests/models/museglimmer/draft_test.cpp - the DFlash 2 drafter on a pack against a float32 reference of the same
// weights, after "The capital of France is" and its pick (Paris). A block drafted in a shared pass (draft_batch, two
// sessions on the same prompt) offers the path through its candidates: the reference's 15 draft ids exactly, their
// confidences within 0.018, and the same block for both sessions bit for bit. A block drafted alone (draft_begin) offers
// the candidates' best-first tree for a solo window instead: 15 nodes marked by the chance 2, the first the path's first
// draft, and the same tree when drafted again; asked for 31 it offers a tree that starts with those 15. A greedy reply
// decoded over 31-node trees, and its rows in one window of 32, give the picks, logits and log probabilities of one row a
// window bit for bit. Needs a Muse Glimmer pack with its drafter (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The oracle follows PierpaoloPernici's community port (its
// reference's first draft after this anchor).
#include "models/museglimmer/adapter.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    {
        program::CommonOptions o;
        o.model = pack;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2;
    req.draft = true;
    req.spec = 32;
    req.ple_io = "ram";   // where the card cannot hold every layer
    model::Started started;
    need(a->start(req, started), "start");
    check(started.sessions.size() == 2, "two sessions start");
    model::ModelSession* ss[2] = {started.sessions[0].get(), started.sessions[1].get()};
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    int32_t next[2] = {-1, -1};
    for (int k = 0; k < 2; ++k) {
        need(ss[k]->prepare(), "prepare");
        need(ss[k]->kv_back(256), "kv_back");
        model::DecodeRequest r;
        r.tokens = prompt, r.n_tokens = 5, r.pos = 0, r.next_token = &next[k];
        need(ss[k]->decode_window(r), "decode");
    }
    check(next[0] == 13796 && next[1] == 13796, "the prompt's last row picks 13796 (Paris)");
    const int32_t want_ids[15] = {26, 589, 3168, 373, 702, 1574, 954, 6996, 323, 290, 6996, 373, 310, 290, 3721};
    const float want_conf[15] = {0.359553f, 0.236964f, 0.736939f, 0.376204f, 0.388987f, 0.524322f, 0.934370f, 0.925524f,
                                 0.533260f, 0.912279f, 0.541244f, 0.341303f, 0.300127f, 0.447202f, 0.380739f};
    // the path: both sessions' blocks in one shared pass
    int32_t ids[2][16] = {};
    float conf[2][16] = {};
    int n[2] = {};
    const int64_t pos[2] = {5, 5};
    const int want_n[2] = {15, 15};
    need(ss[0]->draft_batch(ss, next, pos, want_n, 2), "draft_batch");
    for (int k = 0; k < 2; ++k) need(ss[k]->draft_end(ids[k], conf[k], 15, n[k], {}), "draft_end");
    check(n[0] == 15, "the shared pass offers 15 drafts");
    bool ids_ok = n[0] == 15;
    double max_d = 0;
    for (int i = 0; i < n[0]; ++i) {
        ids_ok = ids_ok && ids[0][i] == want_ids[i];
        max_d = std::max(max_d, (double) std::fabs(conf[0][i] - want_conf[i]));
        std::printf("  %2d: %6d %.4f  (reference %6d %.4f)\n", i, ids[0][i], conf[0][i], want_ids[i], want_conf[i]);
    }
    check(ids_ok, "the path's draft ids are the reference's");
    std::printf("confidences: max abs difference %.4g\n", max_d);
    check(max_d < 0.018, "the path's confidences are within 0.018 of the reference's");
    check(n[1] == n[0] && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 && std::memcmp(conf[0], conf[1], sizeof conf[0]) == 0,
          "both sessions' paths are the same bit for bit");
    // the tree: one session's block alone, twice
    int32_t tids[2][16] = {};
    float tconf[2][16] = {};
    int tn[2] = {};
    for (int k = 0; k < 2; ++k) {
        need(ss[0]->draft_begin(next[0], 5, 15), "draft_begin");
        need(ss[0]->draft_end(tids[k], tconf[k], 15, tn[k], {}), "draft_end");
    }
    bool marked = tn[0] == 15;
    for (int i = 0; i < tn[0]; ++i) marked = marked && tconf[0][i] == 2.0f;
    std::printf("  tree: %d nodes after the root, first %d\n", tn[0], tids[0][0]);
    check(marked, "a lone block offers 15 tree nodes, each marked by the chance 2");
    check(tn[0] > 0 && tids[0][0] == want_ids[0], "the tree's first node is the path's first draft");
    check(tn[1] == tn[0] && std::memcmp(tids[0], tids[1], sizeof tids[0]) == 0, "the same anchor drafts the same tree bit for bit");
    int32_t wids[31] = {};
    float wconf[31] = {};
    int wn = 0;
    need(ss[0]->draft_begin(next[0], 5, 31), "draft_begin");
    need(ss[0]->draft_end(wids, wconf, 31, wn, {}), "draft_end");
    check(wn == 31 && std::memcmp(wids, tids[0], 15 * sizeof wids[0]) == 0, "asked for 31, a tree of 31 nodes that starts with the 15");

    // a greedy reply a row a window on session 1, then over the trees on session 0
    constexpr int kReply = 48, kTop = 5;
    const size_t V = (size_t) started.model->desc().n_vocab, S = (size_t) kernels::kLogprobStride;
    std::vector<int32_t> plain(kReply + 1, next[1]);   // [0] the prompt's pick
    std::vector<std::vector<float>> logits(kReply, std::vector<float>(V)), lps(kReply, std::vector<float>(S));
    for (int i = 0; i < kReply; ++i) {
        model::DecodeRequest r;
        r.tokens = &plain[(size_t) i], r.n_tokens = 1, r.pos = 5 + i, r.next_token = &plain[(size_t) i + 1], r.logits = logits[(size_t) i].data();
        need(ss[1]->decode_window(r), "a row");
        need(ss[1]->row_logprobs(0, 1, &plain[(size_t) i + 1], kTop, lps[(size_t) i].data()), "its log probabilities");
    }
    const auto same_lps = [&](const std::vector<float>& got, int at, int rows) {
        bool same = true;
        for (int t = 0; t < rows; ++t) same = same && std::memcmp(&got[(size_t) t * S], lps[(size_t) (at + t)].data(), (2 + 2 * kTop) * 4) == 0;
        return same;
    };
    bool picks_ok = true, logits_ok = true, lps_ok = true;
    int windows = 0, most = 0;
    std::vector<float> last(V);
    for (int i = 0; i < kReply - 32; ++windows) {
        int32_t w[32] = {plain[(size_t) i]}, out[32] = {};
        float c[32] = {};
        int nd = 0, kept = -1;
        need(ss[0]->draft_begin(w[0], 5 + i, 31), "draft_begin");
        need(ss[0]->draft_end(w + 1, c, 31, nd, {}), "draft_end");
        model::DecodeRequest r;
        r.tokens = w, r.n_tokens = nd + 1, r.pos = 5 + i, r.row_tokens = out, r.tree_accepted = &kept, r.logits = last.data();
        need(ss[0]->decode_window(r), "a tree window");
        check(kept >= 0, "a window of " + std::to_string(nd + 1) + " rows verified as a tree, " + std::to_string(kept) + " drafts kept");
        if (kept < 0) break;
        std::vector<float> got((size_t) (kept + 1) * S);
        need(ss[0]->row_logprobs(0, kept + 1, out, kTop, got.data()), "the kept rows' log probabilities");
        for (int t = 0; t <= kept; ++t) picks_ok = picks_ok && out[t] == plain[(size_t) (i + t + 1)];
        logits_ok = logits_ok && std::memcmp(last.data(), logits[(size_t) (i + kept)].data(), V * 4) == 0;
        lps_ok = lps_ok && same_lps(got, i, kept + 1);
        i += kept + 1, most = std::max(most, kept);
    }
    std::printf("  %d tree windows, at most %d drafts kept\n", windows, most);
    check(picks_ok && logits_ok && lps_ok, "the trees' reply is the plain one: picks, logits and log probabilities");
    {   // the reply's first 32 rows again, in one window
        int32_t out[32] = {}, again = -1;
        std::vector<float> got(32 * S);
        model::DecodeRequest r;
        r.tokens = plain.data(), r.n_tokens = 32, r.pos = 5, r.row_tokens = out, r.logits = last.data();
        need(ss[0]->decode_window(r), "32 rows");
        need(ss[0]->row_logprobs(0, 32, out, kTop, got.data()), "32 rows' log probabilities");
        const std::vector<uint32_t> any((V + 31) / 32, ~0u);
        need(ss[0]->resample_row(30, any.data(), nullptr, again), "a row drawn again");
        check(std::memcmp(out, &plain[1], sizeof out) == 0 && std::memcmp(last.data(), logits[31].data(), V * 4) == 0,
              "32 rows in one window: the picks and logits of one row a window");
        check(same_lps(got, 0, 32) && again == plain[31], "... their log probabilities, and a row drawn again under a mask of every token");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
