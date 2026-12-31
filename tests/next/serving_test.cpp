// The server's decisions: request lines, what of a prompt is held, where its read stops, a reply window by window, pictures,
// the lines that go out, and which conversations are parked.
#include "basalt/kernels/logprobs.hpp"
#include "next/calc/conversation.hpp"
#include "next/calc/parking.hpp"
#include "next/calc/picture.hpp"
#include "next/calc/prompt.hpp"
#include "next/calc/reply.hpp"
#include "next/calc/report.hpp"
#include "next/calc/request.hpp"
#include "next/calc/turns.hpp"
#include "next/data/memory.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace basalt;
using namespace basalt::next;

static int g_failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failed; } } while (0)
using Ids = std::vector<int32_t>;

static void request_lines() {
    Request r = read_request("GEN 12 1,2,3", 100, false);
    CHECK(r.error.empty() && r.max_new == 12 && r.prompt == "1,2,3" && r.how.greedy && !r.seeded && r.how.draw_drafts);
    CHECK(r.logprobs == -1 && r.reply == -1 && r.how.top_p == 1 && r.how.top_k == 0 && r.how.penalty_repeat == 1);
    r = read_request("GEN 5 temperature=0.7 top_k=40 seed=18446744073709551615 later=1 reply=9 logit_bias=3:-100,4:2.5 #7+1,2", 100, false);
    CHECK(r.error.empty() && !r.how.greedy && r.how.temperature == 0.7f && r.how.top_k == 40 && r.how.seed == UINT64_MAX);
    CHECK(r.seeded && !r.how.draw_drafts && r.reply == 9 && r.prompt == "#7+1,2");
    CHECK(r.bias.size() == 100 && std::isinf(r.bias[3]) && r.bias[4] == 2.5f);
    r = read_request("GENI 5 clip=1 /a/file.rec 1,2", 100, false);
    CHECK(r.error.empty() && r.pictures == "/a/file.rec" && r.prompt == "1,2" && r.clip == 1);

    const auto error = [](const std::string& keys, bool more = false) { return read_request("GEN 5 " + keys + " 1", 100, more).error; };
    CHECK(read_request("GEN 0 1", 100, false).error == "bad request: max_new");
    CHECK(read_request("GEN 5", 100, false).error == "bad request: prompt is empty");
    CHECK(read_request("HELLO 1", 100, false).error.starts_with("expected: GEN"));
    CHECK(error("temperature=-1") == "sampling temperature: a number >= 0" && error("temperature=nan") == error("temperature=-1"));
    CHECK(error("top_p=0") == "sampling top_p: 0 < top_p <= 1" && error("top_p=1").empty());
    CHECK(!error("penalty_last_n=4097").empty() && error("penalty_last_n=4096").empty() && !error("logprobs=21").empty());
    CHECK(error("logit_bias=100:1").starts_with("logit_bias: "));
    CHECK(error("tfs=0.5 top_k=20").ends_with("--more-samplers on") && error("tfs=0.5 top_k=20", true).empty());
    CHECK(error("tfs=0.5", true).ends_with("need top_k 1..64") && error("sm_f=0.2 top_k=65", true).ends_with("needs top_k 1..64"));
    CHECK(error("tfs=1 typ=0").empty());   // off
}

static void held_prompts() {
    const HeldPrompt bare = read_held("#12"), more = read_held("#12+3,4");
    CHECK(bare.handle == 12 && bare.more.empty() && more.handle == 12 && more.more == "3,4");
    for (const char* bad : {"#", "#abc", "#12abc", "#12,3", "#-1", "#99999999999999999999"}) CHECK(read_held(bad).handle == 0);
}

static void text_headers() {
    CHECK(has_text("GENT 5 3") && has_text("PROMPT 3") && !has_text("GEN 5 3") && !has_text("PROMPTI 3"));
    TextHeader h = read_text_header("GENT 24 temperature=0 clip=1 61 plain=4:9,20:31");
    CHECK(h.error.empty() && h.command == "GEN 24 temperature=0 clip=1" && h.bytes == 61 && h.control_tokens);
    CHECK((h.plain == std::vector<std::pair<size_t, size_t>>{{4, 9}, {20, 31}}));
    h = read_text_header("SGENT 2 24 seed=4 7 sp=0");
    CHECK(h.command == "SGEN 2 24 seed=4" && h.bytes == 7 && !h.control_tokens);
    h = read_text_header("PROMPT 12");
    CHECK(h.error.empty() && h.command.empty() && h.bytes == 12);
    for (const char* bad : {"GENT 5", "GENT 5 x", "GENT 5 -3", "GENT 5 4294967296", "PROMPT "}) CHECK(!read_text_header(bad).error.empty());
}

static void held() {
    const Text prompt{{1, 2, 3, 9, 9, 4, 5}, {{3, 77}}};
    CHECK(continues({{1, 2, 3}, {}}, prompt) && continues({{1, 2, 3, 9, 9, 4}, {{3, 77}}}, prompt));
    CHECK(!continues({{1, 2, 3, 9, 9, 4, 5}, {{3, 77}}}, prompt));   // the last token always starts the first window
    CHECK(!continues({{1, 2, 4}, {}}, prompt) && !continues({{}, {}}, prompt));
    CHECK(!continues({{1, 2, 3, 9, 9}, {{3, 78}}}, prompt) && !continues({{1, 2, 3, 9}, {}}, prompt));   // another picture
    CHECK(!continues({{1, 2, 3}, {}, false}, prompt));   // read without the control vector

    const Text live{{1, 2}, {}}, shorter{{1}, {}}, longer{{1, 2, 3}, {}}, other{{7}, {}};
    Resume r = resume_point(&live, {&shorter, &other}, prompt);
    CHECK(r.at == 2 && r.checkpoint == -1);
    r = resume_point(&live, {&shorter, &longer, &other}, prompt);
    CHECK(r.at == 3 && r.checkpoint == 1);
    r = resume_point(nullptr, {&other}, prompt);
    CHECK(r.at == 0 && r.checkpoint == -1);

    CHECK(checkpoint_to_drop({5, 1, 3}, 4) == -1 && checkpoint_to_drop({}, 1) == -1);
    CHECK(checkpoint_to_drop({1, 5, 3}, 3) == 2);   // the root stays though it is the oldest
    CHECK(checkpoint_to_drop({4}, 1) == 0);
}

static void spelled_alike() {
    // 10 spells "ab"; 11 "a", 12 "b", 13 "c"; 1 is a control token
    const auto bytes = [](int32_t id) -> std::string_view { return id == 10 ? "ab" : id == 11 ? "a" : id == 12 ? "b" : id == 13 ? "c" : ""; };
    const Text live{{1, 11, 12}, {}};
    Respelled r = respelled(live, {{1, 10, 13}, {}}, 4, 100, bytes);
    CHECK((r.ids == Ids{1, 11, 12, 13}) && r.until == 2 && r.longer == 1);
    CHECK(respelled(live, {{1, 11, 12, 13}, {}}, 4, 100, bytes).ids.empty());        // the same already
    CHECK(respelled(live, {{1, 13, 13}, {}}, 4, 100, bytes).ids.empty());            // another text
    CHECK(respelled(live, {{1, 10, 13}, {}}, 4, 15, bytes).ids.empty());             // no room for one more
    CHECK(respelled(live, {{1, 10, 13}, {{2, 5}}}, 4, 100, bytes).ids.empty());
}

static void more_stops() {
    using At = std::vector<int64_t>;
    CHECK((spaced_stops({}, 0, 1000, 256, 5) == At{256, 512, 768}));
    CHECK((spaced_stops({300, 900}, 0, 1000, 256, 9) == At{256, 300, 556, 812, 900}));   // whole blocks from the stop before
    CHECK((spaced_stops({300}, 0, 1000, 0, 9) == At{300}) && (spaced_stops({300}, 0, 1000, 256, 1) == At{300}));
    CHECK((spaced_stops({}, 100, 1000, 100, 9) == At{356, 612, 868}));
    for (int64_t last = 1; last < 200000; last += 7919) {
        const At all = spaced_stops({last / 3 + 1}, 0, last, 16384, 5);
        CHECK(all.size() <= 5 && std::is_sorted(all.begin(), all.end()) && std::count(all.begin(), all.end(), last / 3 + 1) == 1);
    }
}

static void stops() {
    TokenIds t;
    t.turn = 50, t.reply_role = 60, t.image_pad = 9;
    // system (4 tokens), user, the model's header
    const Text chat{{50, 61, 1, 2, 50, 62, 3, 4, 5, 50, 60}, {}};
    TurnStops s = turn_stops(chat, 0, -1, t, 3);
    CHECK(s.root == 4 && s.turn == 9 && s.media == -1);
    CHECK((stop_positions(s) == std::vector<int64_t>{4, 9}));
    CHECK(turn_stops(chat, 0, -1, t, 5).root == -1 && turn_stops(chat, 0, -1, t, 0).root == -1);   // too short, off
    s = turn_stops(chat, 4, -1, t, 3);
    CHECK(s.root == -1 && s.turn == 9);
    CHECK(turn_stops(chat, 9, -1, t, 3).turn == -1);   // nothing opens after it
    CHECK(turn_stops(chat, 0, 9, t, 3).turn == 4);     // the reply so far starts at 9: no turn in it
    t.tail_role = 62;
    CHECK(turn_stops(chat, 0, -1, t, 0).turn == 4);    // the short turn before the reply stays out
    t.tail_role = -1, t.turn_is_users = true;
    CHECK(turn_stops(chat, 0, -1, t, 3).turn == 10 && turn_stops(chat, 0, 8, t, 3).turn == 7);
    CHECK(turn_stops(chat, 10, -1, t, 3).turn == -1);
    const Text shown{{50, 9, 9, 9, 3, 4, 5}, {{1, 7}}};
    s = turn_stops(shown, 0, -1, t, 0);
    CHECK(s.media == 4 && s.turn == 6);
    CHECK(turn_stops(shown, 4, -1, t, 0).media == -1);
    CHECK((stop_positions({4, 4, 9}) == std::vector<int64_t>{4, 9}));
}

static void room() {
    std::string why;
    CHECK(room_to_write(10, 5, false, 23, why) == 5 && why.empty());
    CHECK(room_to_write(10, 90, true, 23, why) == 5 && why.empty());
    (void) room_to_write(10, 6, false, 23, why);
    CHECK(why == "context_overflow prompt=10 max_new=6 context=23: prompt (10 tokens) + max_new (6) exceeds the context (23)");
    why.clear();
    (void) room_to_write(15, 6, true, 23, why);
    CHECK(why == "context_no_room prompt=15 context=23: prompt (15 tokens) leaves no room to answer in the context (23)");
}

static void relaxed() {
    Reply r;
    r.token = 3, r.most = 10;
    const Window w = next_window(r, {}, {4, 5, 6}, 4);
    const std::vector<float> chances = {.6f, .3f, .9f};
    const Relaxed rule{.5, 100, 50, 51};
    Ids picks = {7, 5, 8, 9};   // rows 0 and 2 drew another token than the draft after them
    int64_t kept = 0;
    CHECK(last_standing(w, picks, chances.data(), rule, false, kept) == 3 && kept == 2 && (picks == Ids{4, 5, 6, 9}));
    picks = {7, 8, 6, 9}, kept = 0;
    CHECK(last_standing(w, picks, chances.data(), rule, false, kept) == 1 && kept == 1 && (picks == Ids{4, 8, 6, 9}));   // 5 is too unlikely
    picks = {7, 5, 6, 9}, kept = 0;
    CHECK(last_standing(w, picks, chances.data(), rule, true, kept) == 0 && kept == 0 && picks[0] == 7);   // a call is exact
    CHECK(last_standing(w, picks, chances.data(), {.5, 4, 50, 51}, false, kept) == 0 && kept == 0);        // so are control tokens
    const Window call = next_window(r, {}, {50, 5, 51, 6}, 5);
    picks = {50, 5, 51, 9, 9}, kept = 0;
    const std::vector<float> sure(4, 1.f);
    CHECK(last_standing(call, picks, sure.data(), rule, false, kept) == 4 && kept == 1);                   // after its end again
    picks = {50, 9, 51, 6, 9}, kept = 0;
    CHECK(last_standing(call, picks, sure.data(), rule, false, kept) == 1 && kept == 0);                   // not inside
    const Ids text = {1, 50, 2, 51, 3};
    CHECK(!in_call(text.data(), 5, true, rule) && in_call(text.data(), 3, false, rule) && in_call(text.data(), 1, true, rule));
}

static void windows() {
    Reply r;
    r.held = {1, 2}, r.token = 3, r.most = 10;
    const Ids ends = {99};
    Window w = next_window(r, {}, {4, 5, 6}, 3);
    CHECK((w.tokens == Ids{3, 4, 5}) && w.drafts() == 2);
    CHECK((next_window(r, {}, {}, 4).tokens == Ids{3}));
    CHECK((next_window(r, {7, 8}, {4}, 2).tokens == Ids{3, 7, 8}));   // the prompt's rows all run

    const Ids good = {4, 9, 6};   // draft 4 stands, 5 does not
    CHECK(last_standing(w, good.data()) == 1);
    auto [a, sent] = after_window(r, w, good.data(), 1, false, ends);
    CHECK(sent.first == 0 && sent.count == 2 && a.finish == nullptr && a.sent == 2 && a.draws == 2);
    CHECK((a.held == Ids{1, 2, 3, 4}) && a.token == 9 && a.accepted == 1 && a.offered == 2 && a.windows == 1);

    const Ids over = {4, 99, 6};   // the reply ends in the window's middle: no row past it stays
    std::tie(a, sent) = after_window(r, w, over.data(), last_standing(w, over.data()), false, ends);
    CHECK(sent.count == 2 && std::string(a.finish) == "stop" && (a.held == Ids{1, 2, 3, 4}));
    r.most = 1;
    std::tie(a, sent) = after_window(r, w, good.data(), 1, false, ends);
    CHECK(sent.count == 1 && std::string(a.finish) == "length" && (a.held == Ids{1, 2, 3}) && a.token == 4);
    r.most = 10;
    std::tie(a, sent) = after_window(r, w, good.data(), 0, true, ends);   // the grammar allows nothing after pick 0
    CHECK(sent.count == 1 && std::string(a.finish) == "error" && (a.held == Ids{1, 2, 3}));
    std::tie(a, sent) = after_window(r, w, good.data(), -1, true, ends);
    CHECK(sent.count == 0 && (a.held == Ids{1, 2, 3}));

    w = next_window(r, {7}, {4}, 3);   // the prompt's last tokens in the first window: their picks are not sent
    const Ids folded = {55, 4, 6};
    CHECK(last_standing(w, folded.data()) == 2);
    std::tie(a, sent) = after_window(r, w, folded.data(), 2, false, ends);
    CHECK(sent.first == 1 && sent.count == 2 && (a.held == Ids{1, 2, 3, 7, 4}) && a.token == 6 && a.offered == 1);

    CHECK((penalty_history(r, w, 4) == Ids{-1, 1, 2, 3, 1, 2, 3, 7, 2, 3, 7, 4}) && penalty_history(r, w, 0).empty());

    CHECK(token_lines(folded.data(), {1, 2}, nullptr, 0) == "T 4\nT 6\n");
    std::vector<float> rows((size_t) kernels::kLogprobStride, 0.f);
    const int32_t next = 8;
    rows[0] = -0.5f, rows[3] = -INFINITY;
    std::memcpy(&rows[2], &next, 4);
    CHECK(token_lines(folded.data(), {1, 1}, rows.data(), 1) == "P 4 -0.500000 8:-9999.000000\nT 4\n");
}

static void pictures() {
    Picture p{2, 1, {1, 2, 3, 4, 5, 6}, 0}, q = p;
    q.rows[0] = 7;
    std::vector<uint8_t> file = picture_record(p, 3);
    const std::vector<uint8_t> second = picture_record(q, 3);
    file.insert(file.end(), second.begin(), second.end());
    const Pictures all = read_records(file, 3);
    CHECK(all.error.empty() && all.all.size() == 2 && all.all[1].rows == q.rows && all.all[0].nx == 2 && all.all[0].ny == 1);
    CHECK(!read_records(file, 4).error.empty() && !read_records({1, 2, 3}, 3).error.empty());
    file.pop_back();
    CHECK(read_records(file, 3).error == "short embeddings file");

    const Placed at = place_pictures({5, 9, 9, 6, 9, 9, 6}, {9}, all);
    CHECK(at.error.empty() && at.images.size() == 2 && at.images[0].start == 1 && at.images[1].start == 4);
    CHECK(at.images[0].key != at.images[1].key && at.overlays[1].from == all.all[1].rows.data() && at.overlays[1].rows == 2 &&
          at.overlays[1].line == 2);
    CHECK(place_pictures({5, 9, 9, 6, 9, 9, 6}, {9}, all).images == at.images);
    CHECK(!place_pictures({5, 9, 9, 6}, {9}, all).error.empty());
    CHECK(place_pictures({5, 9, 9, 6, 9, 9}, {9}, all).error == "the prompt cannot end in an image");

    const float* const px = (const float*) 4096;
    const std::vector<Overlay> parts = overlays_in({{10, 6, px}, {30, 4, px}}, 12, 20, 2);   // a picture's rows inside a read
    CHECK(parts.size() == 2 && parts[0].pos == 0 && parts[0].rows == 4 && parts[0].from == px + 4 && parts[1].pos == 18 && parts[1].rows == 2);
    CHECK(encoded_line(6, {3, 2, {}, 0}, 12.6) == "ENC OK 6 3 2 13");
}

static void lines() {
    Report r;
    r.prompt = 100, r.reused = 60, r.read = 40, r.made = 8, r.windows = 5, r.offered = 6, r.accepted = 3;
    r.prompt_ms = 200, r.decode_ms = 400, r.finish = "stop", r.experts = {30, 90, 10, 0, 0, 0}, r.checkpoints = 2;
    CHECK(done_line(r) == "DONE 8 100 200.0 400.0 stop 3 6 60 30 90 0 0 0.0 40 10 5\n");
    CHECK(progress_line(80, 60, 100, 100) == "PP 80 100 100 200.0\n");
    CHECK(request_text(r) == "prompt 100 tokens = 60 reused + 40 read in 200 ms (200.0 tok/s), 8 generated in 400 ms (20.0 tok/s), "
                             "drafts accepted 3 of 6, 2 checkpoints");
    r.finish = "cancel", r.read = 7;
    CHECK(request_text(r).find("+ 7 of 40 read") != std::string::npos && request_text(r).ends_with("(cancelled)"));
    CHECK(expert_text({}).empty() && expert_text(r.experts).find("33.3% (30 hits / 90 lookups); 10 more") != std::string::npos);
    CHECK(width_text({{}, {2, 0, 20}, {}, {4, 6, 80}}) == "windows of 1 rows: 2, 10.0 ms; 3 rows: 4, 20.0 ms, 75% of the drafts kept");
    CHECK(reply_line(0, 8) == "R temp=0 S=8\n" && window_line({3, 1, true, 0.5, 20, 1.25}) == "W 3 1 1 0.500 20.000 1.250\n");
    CHECK(hash_line(7, {}) == "LH -1 7 14650fb0739d0383\n" && hash_line(7, {1.f, 2.f}) != hash_line(7, {2.f, 1.f}));
    const ExpertUse u = used_since({9, 8, 7, 6, 5, 4}, {1, 1, 1, 1, 1, 1});
    CHECK(u.card == 8 && u.all == 7 && u.offloaded == 6 && u.ram_blobs == 5 && u.file_blobs == 4 && u.file_mb == 3);

    EngineFacts f;
    f.vocab = 9, f.context = 64, f.max_window = 4, f.drafts.most = 3, f.info = "kv=fp8";
    Options o;
    o.spec = 4;
    const ExpertMemory m{100, 200, 300ull << 20, 600ull << 20, 5ull << 30};
    CHECK(memory_line(m, 700, 1ull << 30) ==
          "VRAM reserve_mib=700 expert_slots=100 expert_slots_full=200 expert_cache_mib=300 expert_cache_full_mib=600 vram_free_mib=1024\n");
    CHECK(read_reserve({"VRAM"}, 700) == 700 && read_reserve({"VRAM", "4096"}, 700) == 4096);
    CHECK(read_reserve({"VRAM", "-1"}, 700) == -1 && read_reserve({"VRAM", "4x"}, 700) == -1 && read_reserve({"VRAM", "1", "2"}, 700) == -1);
    CHECK(start_lines(f, m, 1ull << 30, o, {2, 3}, true, "1.0", "abc", {{0, 1, 2, 5}, {7}}) ==
          "INFO logit_bias=9 context=64 spec=4 mtp_max=3 lookup=0 engine=1.0\n"
          "INFO expert_slots=100 expert_cache_mib=300 ram_experts_mib=5120 vram_free_mib=1024 vram_elastic=1\nINFO eos_ids=2,3\nINFO text_prompt=1\n"
          "INFO commit=abc cpu_l3=0-2,5;7\nINFO kv=fp8\n");
    CHECK(chosen_text(-1, "", 0).empty() && chosen_text(1.16, "auto", 15) == "resident 1.2 GB, pool-affinity auto, pool-workers 15");
    f.chosen = chosen_text(-1, "auto", 0);
    CHECK(start_lines(f, m, 0, o, {}, false, "1.0", "abc", {}).starts_with("auto flags: pool-affinity auto\nINFO logit_bias=9"));
}

static void moves() {
    Conversation c;
    c.pos = 10, c.rows = 4;
    CHECK(settle(c, 0).what == Settling::Reset);
    CHECK(settle(c, 12).what == Settling::Keep && settle(c, 12).kept == 2 && settle(c, 14).kept == 4);
    CHECK(settle(c, 10).what == Settling::Refused && settle(c, 15).what == Settling::Refused);   // a window keeps a row at least
    const Conversation d = settled(c, 12);
    CHECK(d.pos == 12 && d.rows == 0 && settle(d, 12).what == Settling::Nothing && settle(d, 11).what == Settling::Refused);
    c.known = false;
    CHECK(settle(c, 12).what == Settling::Refused && settle(c, 0).what == Settling::Reset);   // after a failed call: only from the start
    const CacheSteps steps{300, 10, 100};
    CHECK(cells_for(0, 1000, steps) == 300 && cells_for(290, 1000, steps) == 300 && cells_for(291, 1000, steps) == 400);
    CHECK(cells_for(995, 1000, steps) == 1000 && cells_for(0, 200, steps) == 200);   // the context at most
}

static void parking() {
    ParkingRules ram, disk;
    ram.ram = kGiB, ram.most = 4, disk.disk = kGiB;
    CHECK(shelf_for({100, 0, 0, 0}, {}) == Shelf::None && shelf_for({100, 0, 0, 0}, ram) == Shelf::Ram && shelf_for({0, 0, 0, 0}, ram) == Shelf::None);
    ram.least = 200;
    CHECK(shelf_for({100, 0, 0, 0}, ram) == Shelf::None && shelf_for({200, 0, 0, 0}, ram) == Shelf::Ram);
    CHECK(shelf_for({8191, 0, 0, 0}, disk) == Shelf::None && shelf_for({8192, 0, 0, 0}, disk) == Shelf::Disk);
    CHECK(shelf_for({20000, 19000, 19000, 0}, disk) == Shelf::None && shelf_for({20000, 19000, 2000, 0}, disk) == Shelf::Disk);   // its next turn; a branch
    CHECK(!worth_disk({20000, 19000, 0, 15000}, disk) && worth_disk({20000, 19000, 0, 14000}, disk) && !worth_disk({20000, 19000, 0, 0}, ram));
    CacheRows r;
    r.keys.bytes = 100, r.index.bytes = 11;
    CHECK(parked_bytes({r, r}, 10, 1000, 3) == 222 + 3 * 1040);
    // a copy across the seam of two kinds of memory is two; one that ends or starts there stays one
    std::vector<uint8_t> cache(100), shelf(100);
    const auto cut = cut_at({&cache[40]}, {{&cache[0], &shelf[0], 40}, {&cache[30], &shelf[5], 20}, {&cache[40], &shelf[60], 10}});
    CHECK(cut.size() == 4 && cut[0].bytes == 40 && cut[1].bytes == 10 && cut[2].cache == &cache[40] && cut[2].ram == &shelf[15] && cut[2].bytes == 10 &&
          cut[3].ram == &shelf[60] && cut[3].bytes == 10);
    Options o;
    o.conversation_cache_mib = 100, o.conversation_cache_disk_mib = 200, o.conversation_cache_min_free_mib = 10;
    const ParkingRules both = parking_rules(o, kGiB);
    CHECK(both.ram == 100 * kMiB && both.disk == 200 * kMiB && both.left_free == 2 * kGiB && both.most == 4);
    o.prompt_cache = 0;
    CHECK(parking_rules(o, kGiB).ram == 0 && parking_rules(o, kGiB).disk == 0);
}

static void turns() {
    const SlotRequest one = slot_request("BGEN 1 20 temp=0.5 more=1 4,5", 2), pictures = slot_request("BGENI 0 7 /tmp/a 4,5", 2);
    CHECK(one.error.empty() && one.slot == 1 && one.line == "GEN 20 temp=0.5 more=1 4,5");
    CHECK(pictures.error.empty() && pictures.slot == 0 && pictures.line == "GENI 7 /tmp/a 4,5");
    CHECK(read_request(one.line, 10, false).error.empty());
    for (const char* bad : {"BGEN 2 5 1,2", "BGEN 0 0 1,2", "BGEN -1 5 1", "BGEN x", "BGEN ", "BGENI 9 4 f 1"}) CHECK(!slot_request(bad, 2).error.empty());
    CHECK(slot_named("BSTOP 3") == 3 && slot_named("BSTOP") == -1 && slot_named("BSTOP x") == -1);
    CHECK(match_line(7, 3) == "PMATCH 7 0:0 0:0 0:0\n" && match_line(7, 0) == "PMATCH 7\n");   // a pair for each slot
    CHECK(!turn_is_over(100, 1) && turn_is_over(260, 1));          // a client sees its reply move
    CHECK(!turn_is_over(700, 40) && turn_is_over(800, 40));        // a dear change is made less often
    CHECK(!turn_is_over(900, 500) && turn_is_over(1000, 500));     // but the others do not wait for long
    const int32_t picks[] = {4, 6, 9};
    CHECK(slot_lines(3, picks, {1, 2}, nullptr, 0) == "BT 3 6 9\n" && slot_lines(3, picks, {1, 0}, nullptr, 0).empty());
    std::vector<float> rows((size_t) kernels::kLogprobStride * 2, -9999.f);
    rows[0] = -0.5f;
    CHECK(slot_lines(1, picks, {0, 1}, rows.data(), 0) == "BP 1 4 -0.500000\nBT 1 4\n");
    Report r;
    r.made = 12, r.finish = "stop", r.decode_ms = 34.56, r.accepted = 5, r.offered = 7, r.windows = 6;
    CHECK(slot_done_line(2, r) == "BDONE 2 12 stop 34.6 5 7 6\n" && yield_line(2, r).empty());
    r.yielded = 400;
    CHECK(yield_line(2, r) == "YIELDED 2 400\n");
    CacheRows c;
    c.rows = 48, c.page = 16, c.index_rows = 13, c.keys.bytes = 480, c.key_scales.bytes = 96, c.index.bytes = 130;
    CHECK((bytes_for_good(c, 0, 0) == std::array<uint64_t, 5>{}) && (bytes_for_good(c, 16, 1) == std::array<uint64_t, 5>{}));
    CHECK((bytes_for_good(c, 32, 5) == std::array<uint64_t, 5>{160, 0, 32, 0, 40}));
}

int main() {
    turns();
    moves();
    request_lines();
    held_prompts();
    text_headers();
    held();
    spelled_alike();
    stops();
    more_stops();
    room();
    windows();
    relaxed();
    pictures();
    lines();
    parking();
    std::printf(g_failed ? "%d failures\n" : "serving_test: ok\n", g_failed);
    return g_failed ? 1 : 0;
}
