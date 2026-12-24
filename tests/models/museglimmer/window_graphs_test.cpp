// tests/models/museglimmer/window_graphs_test.cpp - a session's window graphs stay within the device memory counted for
// them (session_graphs) as a conversation passes launch bounds, and a full card costs a window its graph, never the
// reply: windows of every row count, run direct and then again, give the same logits bits both times. Needs a Muse Glimmer
// pack (argument or BASALT_MUSEGLIMMER_PACK), a GPU and the page-locked RAM for the layers the card has no room for; exits
// 77 without a pack or a GPU.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

constexpr int kSpec = 32, kContext = 16384;
constexpr uint64_t kMiB = 1ull << 20;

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

uint64_t free_bytes() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return free_b;
}

struct Conversation {
    model::ModelSession& s;
    size_t vocab;
    int64_t read = 0;

    void read_to(int64_t end) {
        std::vector<int32_t> t;
        for (int64_t i = read; i < end; ++i) t.push_back(token_at(i));
        model::PrefillRequest p;
        p.tokens = t.data(), p.n_tokens = p.total_tokens = (int) t.size(), p.pos = read;
        need(s.prefill_chunk(p), "prefill");
        read = end;
    }

    std::vector<float> window(int rows) {
        std::vector<int32_t> t, picks((size_t) rows);
        for (int i = 0; i < rows; ++i) t.push_back(token_at(read + i));
        std::vector<float> logits(vocab);
        model::DecodeRequest r;
        r.tokens = t.data(), r.n_tokens = rows, r.pos = read, r.row_tokens = picks.data(), r.logits = logits.data();
        need(s.decode_window(r), "window");
        return logits;
    }

    std::vector<std::vector<float>> every_window() {
        std::vector<std::vector<float>> l;
        for (int rows = 1; rows <= kSpec; ++rows) l.push_back(window(rows));
        return l;
    }
};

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
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = "nvfp4";
    req.draft = true;
    req.spec = kSpec;
    req.ple_io = "ram";
    model::Started started;
    need(a->start(req, started), "start");
    Conversation c{*started.sessions.front(), (size_t) started.model->desc().n_vocab};
    need(c.s.prepare(), "prepare");
    // the whole context's cells and the layers beside them are in place: only graphs take device memory from here on
    need(c.s.kv_back(kContext), "kv_back");
    c.s.kv_room_take();

    {   // no graph yet and nothing left on the card: no old graph can make way for a new one
        c.read_to(600);   // a launch bound of 1,024 keys
        const std::vector<std::vector<float>> direct = c.every_window();
        std::vector<void*> held;
        for (uint64_t piece = 256 * kMiB; piece >= kMiB; piece /= 2)
            for (void* p = nullptr; cudaMalloc(&p, piece) == cudaSuccess;) held.push_back(p);
        cudaGetLastError();
        check(c.every_window() == direct, "a full card (" + std::to_string(free_bytes() / kMiB) + " MiB free): the same logits bits");
        for (void* p : held) cudaFree(p);
    }

    uint64_t before = 0;
    for (const int64_t at : {1100, 2100}) {   // launch bounds of 2,048 and 4,096 keys
        c.read_to(at);
        const std::vector<std::vector<float>> direct = c.every_window();
        if (!before) before = free_bytes();
        check(c.every_window() == direct, "windows captured after " + std::to_string(at) + " tokens: the same logits bits");
        const uint64_t now = free_bytes(), taken = before > now ? before - now : 0;
        const uint64_t counted = models::museglimmer::session_graphs(kSpec);
        check(taken <= counted, "the graphs hold " + std::to_string(taken / kMiB) + " MiB of the " + std::to_string(counted / kMiB) + " counted for them");
    }
    const std::vector<float> last = c.window(kSpec);
    check(c.window(kSpec) == last, "a replayed window: the same logits bits");

    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
