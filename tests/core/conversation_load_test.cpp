// The conversation load's plan (core/conversation_load.hpp) on given tables and images: the cut, a K/V buffer's bytes
// at a cut, the layers' shapes and their checks, the blocks a load reads, a section's part of its destination, and a
// queued image cut in RAM.  No files, no store.
#include "basalt/core/conversation_load.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

using namespace basalt::core;
using namespace basalt::core::conversation_file;
using namespace basalt::core::conversation_load;

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%-64s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) ++fails;
}

void cut_case() {
    const std::vector<int64_t> checks = {40, 12, 90};
    Cut c = plan_cut(checks, 90);
    check(c.live == 2 && c.root == 1, "cut at a checkpoint: that state, the shortest as root");
    c = plan_cut(checks, 100);
    check(c.live == -1 && c.root == 1, "cut past every checkpoint: the live state");
    c = plan_cut(checks, 12);
    check(c.live == 1 && c.root == -1, "cut at the root itself: no root below it");
    c = plan_cut({}, 7);
    check(c.live == -1 && c.root == -1, "no checkpoints: live state, no root");
}

void part_bytes_case() {
    check(kv_part_bytes(kK, 1000, 100, 0, 40, 0) == 400, "K/V bytes scale with the cells");
    check(kv_part_bytes(kK, 1000, 0, 0, 40, 0) == 0, "no stored cells: none");
    check(kv_part_bytes(kPooled, 600, 100, 6, 40, 3) == 300, "pooled bytes scale with the rows");
    check(kv_part_bytes(kPooled, 600, 100, 0, 40, 3) == 0, "no stored rows: none");
}

Section sec(uint32_t kind, uint32_t index, std::initializer_list<int64_t> meta) {
    Section s;
    std::memset(&s, 0, sizeof s);
    s.kind = kind;
    s.index = index;
    int i = 0;
    for (int64_t m : meta) s.meta[i++] = m;
    return s;
}

// one layer of 64 stored cells, pages of 16, pooled rows behind 8 cells: cells (format, cells, heads, dim, page,
// rows, idx) and rates (k, v, ks, vs per cell, row)
std::vector<Section> one_layer(int64_t page = 16, int64_t rows = 9) {
    return {sec(kKvHead, 0, {1, 64, 2, 8, page, rows, 4}), sec(kKvRate, 0, {32, 32, 2, 2, 16})};
}

void layers_case() {
    Header h{};
    h.n_kv = 1;
    std::vector<KvLayer> out;
    const char* why = kv_layers(one_layer(), h, 40, 8, 0, out);
    check(why == nullptr && out.size() == 1, "one layer: its shapes");
    check(out[0].shape.cells == 48 && out[0].shape.pooled_rows == 6, "cut at 40: whole pages, rows to the match");
    check(out[0].want[0] == 48 * 32 && out[0].want[2] == 48 * 2 && out[0].want[4] == 6 * 16, "bytes up to the cut");
    why = kv_layers(one_layer(), h, 70, 8, 0, out);
    check(why && std::string(why) == "K/V shorter than the match", "a cut past the stored cells is refused");
    why = kv_layers(one_layer(0), h, 40, 8, 0, out);
    check(why && std::string(why) == "bad K/V extents", "pages of no size are refused");
    why = kv_layers(one_layer(), h, 40, 8, 128, out);
    check(why && std::string(why) == "bad K/V extents", "stored cells below the tail are refused");
    why = kv_layers({one_layer()[0]}, h, 40, 8, 0, out);
    check(why && std::string(why) == "a K/V layer without its shapes", "a layer without rates is refused");
    why = kv_layers({sec(kKvHead, 3, {1, 64, 2, 8, 16, 9, 4})}, h, 40, 8, 0, out);
    check(why && std::string(why) == "a K/V layer out of range", "a layer past n_kv is refused");
    why = kv_layers({one_layer()[0], sec(kKvRate, 0, {-1, 32, 2, 2, 16})}, h, 40, 8, 0, out);
    check(why && std::string(why) == "bad K/V rates", "a negative rate is refused");
}

void blocks_case() {
    std::vector<KvLayer> layers(2);
    layers[0].shape.cells = 4096 * 2;
    layers[1].shape.cells = 100;
    check(blocks_needed(layers, 5, 4096, 8) == 2, "the blocks below the longest layer's end");
    layers[1].shape.pooled_rows = 4096 * 3 / 8 + 1;   // the row past block 3's last whole one reaches into block 3
    check(blocks_needed(layers, 5, 4096, 8) == 4, "a pooled row past the cells reaches one block on");
    check(blocks_needed(layers, 2, 4096, 8) == 2, "at most the stored blocks");
    Rate r;
    r.cell[1] = 3;
    r.row = 5;
    uint64_t n = 0;
    check(block_section_bytes(r, 1, 4096, 8, n) && n == 3 * 4096, "a block's cells section");
    check(block_section_bytes(r, 4, 4096, 8, n) && n == 5 * 512, "a block's pooled section");
    r.cell[0] = ~0ull;
    check(!block_section_bytes(r, 0, 4096, 8, n), "an overflowing block section is refused");
}

void take_case() {
    Take t;
    check(plan_take(4, 10, 10, 100, 100, 0, t) && t.need == 0 && t.covered == 0, "an empty range takes nothing");
    check(plan_take(4, 10, 20, 100, 100, 8, t) && t.base == 40 && t.need == 40 && t.covered == 48,
          "a range: where it goes and how much");
    check(!plan_take(4, 10, 20, 39, 100, 0, t), "a section shorter than the range is refused");
    check(!plan_take(4, 10, 20, 100, 70, 0, t), "a range past the destination is refused");
    check(!plan_take(4, 0, 20, 100, 100, 30, t), "covering more than the destination is refused");
}

void queued_case() {
    SavedConversation src;
    src.live.ids.assign(40, 7);
    src.live.state_a = {1, 2, 3};
    ConversationCheckpoint root;
    root.ids.assign(12, 7);
    root.state_a = {9};
    root.used = 5;
    ConversationCheckpoint mid;
    mid.ids.assign(30, 7);
    mid.state_a = {4, 4};
    mid.source = ConversationCheckpoint::kPeriodic;
    src.checkpoints = {root, mid};
    ConversationKv kv;
    kv.page_size = 16;
    kv.cells = 48;
    kv.k.resize(48 * 2);
    kv.v.resize(48 * 2);
    src.kv.push_back(kv);

    SavedConversation img;
    img.live.ids.assign(30, 7);
    std::string error;
    check(cut_queued(src, 30, 8, img, error), "a queued image cut at a checkpoint");
    check(img.live.state_a.size() == 2 && img.checkpoints.size() == 2, "its state there, the root and it again");
    check(img.checkpoints[0].used == 0 && img.checkpoints[1].source == ConversationCheckpoint::kPeriodic,
          "the root unused, the checkpoint keeps what took it");
    check(img.kv.size() == 1 && img.kv[0].cells == 32 && img.kv[0].k.size() == 64, "the K/V up to the cut");

    SavedConversation none;
    none.live.ids.assign(20, 7);
    check(!cut_queued(src, 20, 8, none, error) && error == "conversation store: no state at the match",
          "a cut between checkpoints is refused");
}

void checkpoints_case() {
    SavedConversation img;
    img.live.ids.assign(30, 7);
    img.live.state_b = {5};
    ConversationCheckpoint root;
    root.ids.assign(12, 7);
    cut_checkpoints(img, std::move(root), Cut{1, 0}, {ConversationCheckpoint::kRoot, ConversationCheckpoint::kPeriodic});
    check(img.checkpoints.size() == 2 && img.checkpoints[0].source == ConversationCheckpoint::kRoot &&
              img.checkpoints[1].source == ConversationCheckpoint::kPeriodic && img.checkpoints[1].state_b.size() == 1,
          "the root and the live state as its checkpoint, with their sources");
    SavedConversation live;
    cut_checkpoints(live, ConversationCheckpoint{}, Cut{}, {});
    check(live.checkpoints.empty(), "a live cut with no root adds none");
}

}  // namespace

int main() {
    cut_case();
    part_bytes_case();
    layers_case();
    blocks_case();
    take_case();
    queued_case();
    checkpoints_case();
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
