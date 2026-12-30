// src/models/mistral5/next/act/session.hpp - Mistral 5's engine: one conversation on the card.
//
// The position a call starts at says how many of the last window's rows are kept (calc/conversation).
//
// Threads: the caller's alone; the experts and the reader have theirs.
#pragma once

#include "models/mistral5/next/act/reader.hpp"
#include "models/mistral5/next/act/tower.hpp"
#include "next/act/cache_room.hpp"
#include "next/act/draws.hpp"

#include <memory>

namespace basalt::mistral5 {

class Session final : public next::Engine {
public:
    Session(std::unique_ptr<Model> model, ExpertsStart experts);
    ~Session() override;

    const next::EngineFacts& facts() const override { return facts_; }
    void fit(int64_t pos, bool shrink) override { caches_.fit(pos, shrink); }
    void read(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<Overlay>& pictures,
              const next::Stops& stops, const next::ReadWatch& watch) override;

    const int32_t* window(const int32_t* tokens, int rows, int64_t pos, const next::Drawing& d) override;
    void set_bias(const float* bias) override { draws_.set_bias(bias); }
    int32_t draw_again(int row, const float* bias) override { return draws_.again(row, bias); }
    std::vector<float> logprobs(int row, const std::vector<int32_t>& picks, int top) override { return draws_.logprobs(row, picks, top); }
    std::vector<float> logits(int row) override { return draws_.logits(row); }

    void draft_begin(int32_t anchor, int64_t pos, int n) override;
    next::Drafts draft_end(const std::function<bool(const float* chance, int made, int most)>& worth) override;

    void save_state(int64_t pos, uint8_t* to) override;
    void load_state(int64_t pos, const uint8_t* from) override;

    std::vector<next::Picture> encode(const std::vector<next::ImageFile>& files) override;

    next::ExpertUse expert_use() const override;
    std::string work_line() override;
    next::ExpertMemory expert_memory() const override { return experts_->tiers().memory(); }
    void leave_free(uint64_t bytes) override;
    void sleep() override;
    void wake() override { caches_.wake(set_.reserve, least_tier_); }
    void save_learned(const char* why) override { experts_->save_profile(why); }

private:
    void open_caches();
    void open_reader(const MemoryPlan& plan);
    void open_tier();
    Card card() const { return {s_, model_->weights(), work_.state, tables_, experts_->use()}; }
    void settle_at(int64_t pos);
    void forward(const int32_t* tokens, int rows, int64_t pos, int heads, const std::vector<Overlay>& pictures);
    void draft_step(int step);

    std::unique_ptr<Model> model_;
    const Spec& s_;
    const Settings& set_;
    next::EngineFacts facts_;
    uint64_t least_tier_ = 0;   // bytes of the VRAM tier a prompt chunk borrows at least
    next::Device card_;
    next::Draws draws_;
    next::Region region_, mapped_, results_;
    Work work_;
    ExpertTables tables_;
    next::CacheRoom caches_;      // the indexer's keys on the card, the attention rows in RAM (--kv-resident)
    std::unique_ptr<Experts> experts_;
    std::unique_ptr<Reader> reader_;
    std::unique_ptr<Tower> tower_;   // --vision
    next::Conversation c_;

    // the drafter's chain: drafts asked for, steps launched, steps since the last window
    int asked_ = 0, launched_ = 0, logged_ = 0;
    int64_t steps_ = 0, steps_saved_ = 0;
    int32_t* drafted_ = nullptr;         // page-locked, like the next
    float* drafted_lp_ = nullptr;
    next::ExpertCounts told_;   // the counts work_line has told of
};

}  // namespace basalt::mistral5
