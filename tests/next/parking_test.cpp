// tests/next/parking_test.cpp - a conversation taken off an engine and put back on it, from RAM and from disk.
#include "next/act/parking.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/prompt.hpp"
#include "next/data/memory.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace basalt;
using namespace basalt::next;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

namespace {

constexpr int kHeads = 2, kDim = 64, kPage = 16, kStep = 4, kKey = 8;
constexpr size_t kState = 4096;

/// Caches in RAM, with an index in the first of them; rows and states are made from the tokens before them.
class Card final : public Engine {
public:
    explicit Card(int64_t context) {
        facts_.context = context, facts_.state_bytes = kState, facts_.parked_as = "test", facts_.index_step = kStep;
        for (auto& c : cache_) c.assign((size_t) (context * kHeads * kDim), 0);
        index_.assign((size_t) (context / kStep + 2) * kKey, 0);
    }
    const EngineFacts& facts() const override { return facts_; }
    void fit(int64_t, bool) override {}
    void read(const int32_t* tokens, int64_t n, int64_t pos, int64_t, const std::vector<Overlay>&, const Stops& stops, const ReadWatch&) override {
        for (int64_t i = 0; i < n; ++i) {
            for (int c = 0; c < 2; ++c)
                std::memset(cache_[c].data() + (pos + i) * kHeads * kDim, (tokens[i] + c) & 0xff, kHeads * kDim);
            if ((pos + i) % kStep == kStep - 1) std::memset(index_.data() + (pos + i) / kStep * kKey, tokens[i] & 0xff, kKey);
            state_ = state_ * 31 + tokens[i];
            for (size_t s = 0; s < stops.at.size(); ++s)
                if (stops.at[s] == pos + i + 1) save_state(pos + i + 1, stops.to[s]);
        }
    }
    void save_state(int64_t, uint8_t* to) override { std::memset(to, 0, kState), std::memcpy(to, &state_, sizeof state_); }
    void load_state(int64_t, const uint8_t* from) override { std::memcpy(&state_, from, sizeof state_); }
    std::vector<CacheRows> cache_rows(int64_t pos) const override {
        std::vector<CacheRows> out;
        for (int c = 0; c < 2; ++c) {
            CacheRows r{7, (int64_t) round_up((uint64_t) pos, kPage), kPage, kHeads, kDim / 2};
            r.keys = {const_cast<uint8_t*>(cache_[c].data()), (uint64_t) r.rows * kHeads * kDim};
            if (c == 0) r.index_rows = pos / kStep + 1, r.index_dim = kKey, r.index = {const_cast<uint8_t*>(index_.data()), (uint64_t) r.index_rows * kKey};
            out.push_back(r);
        }
        return out;
    }
    void copy_rows(const std::vector<RowCopy>& list, bool out) override {
        for (const RowCopy& c : list) std::memcpy(out ? c.ram : c.cache, out ? c.cache : c.ram, c.bytes);
    }
    Drawn window(const int32_t*, int, int64_t, const Drawing&) override { return {}; }
    void set_bias(const float*) override {}
    int32_t draw_again(int, const float*) override { return 0; }
    std::vector<float> logprobs(int, const std::vector<int32_t>&, int) override { return {}; }
    std::vector<float> logits(int) override { return {}; }
    void draft_begin(int32_t, int64_t, int) override {}
    Drafts draft_end(const std::function<bool(const float*, int, int)>&) override { return {}; }
    std::vector<Picture> encode(const std::vector<ImageFile>&) override { return {}; }
    ExpertUse expert_use() const override { return {}; }
    ExpertMemory expert_memory() const override { return {}; }
    void leave_free(uint64_t) override {}
    void sleep() override {}
    void wake() override {}
    std::string work_line() override { return {}; }
    void save_learned(const char*) override {}

    /// What a conversation of `n` rows reads of the card.
    std::vector<uint8_t> seen(int64_t n) const {
        std::vector<uint8_t> s;
        for (const auto& c : cache_) s.insert(s.end(), c.begin(), c.begin() + n * kHeads * kDim);
        s.insert(s.end(), index_.begin(), index_.begin() + n / kStep * kKey);
        s.insert(s.end(), (const uint8_t*) &state_, (const uint8_t*) (&state_ + 1));
        return s;
    }
    void begin() { state_ = 1; }

private:
    EngineFacts facts_;
    std::vector<uint8_t> cache_[2], index_;
    uint64_t state_ = 1;
};

Text talk(int64_t n, int32_t seed) {
    Text t;
    for (int64_t i = 0; i < n; ++i) t.ids.push_back((int32_t) ((i * 7 + seed * (i / 100 + 1)) % 5000));
    return t;
}

/// One conversation gives way to another and comes back, all of it and at its checkpoint.
void there_and_back(const ParkingRules& rules, const std::string& pack, bool again) {
    Card card(20000);
    Checkpoints checkpoints(kState, 4, 5);
    const Text a = talk(12001, 3), b = talk(9000, 11);
    std::vector<uint8_t> whole, early;
    {
        Parking parking(card, rules, pack);
        uint8_t* const block = checkpoints.take();
        card.read(a.ids.data(), 10000, 0, 10000, {}, {{9000}, {block}}, {});
        checkpoints.keep({{a.ids.begin(), a.ids.begin() + 9000}, {}}, block);
        Card half(20000);
        half.read(a.ids.data(), 9000, 0, 9000, {}, {}, {});
        early = half.seen(9000), whole = card.seen(10000);
        CHECK(parking.find(a).tokens == 0);
        const Text live{{a.ids.begin(), a.ids.begin() + 10000}, {}};
        if (again) parking.close(&live, checkpoints);   // the process ends; the next one finds it
        else parking.park(live, checkpoints, 0, 0);
    }
    if (!again && rules.disk == 0) return;
    Parking parking(card, rules, pack);
    card.begin(), checkpoints.clear();
    card.read(b.ids.data(), 9000, 0, 9000, {}, {}, {});
    const Parking::Found f = parking.find(a);
    CHECK(f.on_disk && f.tokens >= 9000 && f.tokens <= 10000);
    const auto in = parking.take(a, f);
    CHECK(in != nullptr);
    if (in == nullptr) return;
    Text back;
    const int64_t at = parking.put_back(*in, back, checkpoints);
    CHECK(at == f.tokens && back.ids == std::vector<int32_t>(a.ids.begin(), a.ids.begin() + at));
    CHECK(card.seen(at) == (at == 10000 ? whole : early));
    CHECK(checkpoints.size() >= 1 && resume_point(nullptr, checkpoints.held(), a).at == 9000);
}

void in_ram() {
    ParkingRules rules;
    rules.ram = 256 * kMiB, rules.most = 2;
    Card card(20000);
    Checkpoints checkpoints(kState, 4, 5);
    Parking parking(card, rules, "");
    const Text a = talk(3001, 3), b = talk(500, 11);
    uint8_t* const block = checkpoints.take();
    card.read(a.ids.data(), 3000, 0, 3000, {}, {{2000}, {block}}, {});
    checkpoints.keep({{a.ids.begin(), a.ids.begin() + 2000}, {}}, block);
    const std::vector<uint8_t> was = card.seen(3000);
    const Text live{{a.ids.begin(), a.ids.begin() + 3000}, {}};
    parking.park(live, checkpoints, 0, 0);
    card.begin(), checkpoints.clear();
    card.read(b.ids.data(), 500, 0, 500, {}, {}, {});
    CHECK(card.seen(3000) != was && parking.find(b).tokens == 0);
    const Parking::Found f = parking.find(a);
    CHECK(f.tokens == 3000 && !f.on_disk);
    Text back;
    const auto in = parking.take(a, f);
    CHECK(in != nullptr && parking.find(a).tokens == 0);
    CHECK(parking.put_back(*in, back, checkpoints) == 3000 && back.ids == live.ids && card.seen(3000) == was && checkpoints.size() == 1);
    Text other = a;
    other.images = {{10, 77}};
    parking.park(live, checkpoints, 0, 0);
    CHECK(parking.find(other).tokens == 0 && parking.find(a).tokens == 3000);   // the same tokens, another picture
    parking.shed();
    CHECK(parking.find(a).tokens == 0);
}

/// A read that saves several states at once gets no more blocks than there is RAM for: the ones kept give way, the root last.
void in_a_small_pool() {
    Checkpoints checkpoints(kState, 4, 5);
    std::vector<uint8_t*> blocks, more;
    for (int i = 0; i < 4; ++i) blocks.push_back(checkpoints.take()), checkpoints.keep(talk(100 * (i + 1), 3), blocks.back());
    CHECK(checkpoints.size() == 4);
    for (int i = 0; i < 3; ++i) more.push_back(checkpoints.take());
    CHECK(checkpoints.size() == 2 && checkpoints.held()[0]->ids.size() == 100 && checkpoints.held()[1]->ids.size() == 400);
    CHECK(more[1] == blocks[1] && more[2] == blocks[2]);
    for (int i = 0; i < 3; ++i) checkpoints.keep(talk(100 * (i + 5), 3), more[(size_t) i]);
    CHECK(checkpoints.size() == 4 && checkpoints.held()[0]->ids.size() == 100);
}

/// Two conversations take turns on the card: each comes back as it was, its copy taking only what is new.
void in_turns() {
    ParkingRules rules;
    rules.ram = 256 * kMiB, rules.most = 2;
    Card card(20000);
    Checkpoints checkpoints(kState, 4, 5);
    Parking parking(card, rules, "");
    const Text all[2] = {talk(6000, 3), talk(6000, 11)};
    const auto start = [](const Text& t, int64_t n) { return Text{{t.ids.begin(), t.ids.begin() + n}, {}}; };
    std::unique_ptr<core::SavedConversation> copy[2];
    std::vector<uint8_t> was[2];
    int64_t at[2] = {1000, 77};
    for (int i = 0; i < 2; ++i) {
        uint8_t* const block = checkpoints.take();
        card.begin(), checkpoints.clear();
        card.read(all[i].ids.data(), at[i], 0, at[i], {}, {{50}, {block}}, {});
        checkpoints.keep(start(all[i], 50), block);
        was[i] = card.seen(at[i]);
        CHECK(parking.lift(start(all[i], at[i]), checkpoints, copy[i]) && copy[i]->checkpoints.size() == 1);
    }
    checkpoints.clear();
    for (int turn = 0; turn < 60; ++turn) {
        const int i = turn % 2;
        CHECK(parking.restore(*copy[i], false) == at[i] && card.seen(at[i]) == was[i]);
        const int64_t n = 1 + turn * 7 % 41;   // within a page, to its end, past it
        card.read(all[i].ids.data() + at[i], n, at[i], n, {}, {}, {});
        at[i] += n, was[i] = card.seen(at[i]);
        CHECK(parking.lift(start(all[i], at[i]), checkpoints, copy[i]));
    }
    parking.bring_checkpoints(*copy[1], checkpoints);
    CHECK(checkpoints.size() == 1 && resume_point(nullptr, checkpoints.held(), all[1]).at == 50);
    ParkingRules full = rules;
    full.left_free = 1ull << 60;   // more than there is
    Parking none(card, full, "");
    std::unique_ptr<core::SavedConversation> refused;
    CHECK(!none.lift(start(all[0], at[0]), checkpoints, refused) && !refused);
}

}  // namespace

int main() {
    in_ram(), in_a_small_pool(), in_turns();
    const std::filesystem::path folder = std::filesystem::temp_directory_path() / ("parking_test_" + std::to_string((uintptr_t) &failures));
    std::filesystem::create_directories(folder);
    const std::string pack = (folder / "pack").string();
    std::ofstream(pack) << "the pack";
    ParkingRules disk;
    disk.disk = kGiB, disk.folder = (folder / "conversations").string();
    there_and_back(disk, pack, false);
    std::filesystem::remove_all(disk.folder);
    there_and_back(disk, pack, true);
    std::filesystem::remove_all(folder);
    if (failures == 0) std::printf("ok\n");
    return failures != 0;
}
