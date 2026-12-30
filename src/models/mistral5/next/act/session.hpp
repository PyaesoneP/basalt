// src/models/mistral5/next/act/session.hpp - Mistral 5's engine: one conversation on the card.
//
// The position a call starts at says how many of the last window's rows are kept (calc/conversation).
//
// Threads: the caller's alone; the experts and the reader have theirs.
#pragma once

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/next/act/reader.hpp"
#include "models/mistral5/next/act/tower.hpp"
#include "models/mistral5/next/calc/conversation.hpp"

#include <memory>

namespace basalt::mistral5 {

class Session final : public next::Engine {
public:
    Session(std::unique_ptr<Model> model, ExpertsStart experts);
    ~Session() override;

    const next::EngineFacts& facts() const override { return facts_; }
    void fit(int64_t pos, bool shrink) override;
    bool reads_layers(int64_t n) const override;
    void read(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<Overlay>& pictures,
              const next::Stops& stops, const next::ReadWatch& watch) override;

    const int32_t* window(const int32_t* tokens, int rows, int64_t pos, const next::Drawing& d) override;
    void set_bias(const float* bias) override;
    int32_t draw_again(int row, const float* bias) override;
    std::vector<float> logprobs(int row, const std::vector<int32_t>& picks, int top) override;
    std::vector<float> logits(int row) override;

    void draft_begin(int32_t anchor, int64_t pos, int n) override;
    next::Drafts draft_end(const std::function<bool(const float* chance, int made, int most)>& worth) override;

    void save_state(int64_t pos, uint8_t* to) override;
    void finish_save() override;
    void load_state(int64_t pos, const uint8_t* from) override;

    std::vector<next::Picture> encode(const std::vector<next::ImageFile>& files) override;

    next::ExpertUse expert_use() const override;
    std::string work_line() override;
    void save_learned(const char* why) override { experts_->save_profile(why); }

private:
    void open_caches();
    void open_reader(const MemoryPlan& plan);
    void open_tier();
    /// `bytes` of the card in one piece for `work`, taken from the VRAM tier's experts for the time.
    void borrow(uint64_t bytes, const std::function<void(uint8_t* at)>& work);
    Card card() const { return {s_, model_->weights(), work_.state, tables_, experts_->use()}; }
    void settle_at(int64_t pos);
    void back(int64_t cells, bool grow);
    void forward(const int32_t* tokens, int rows, int64_t pos, int heads, const std::vector<Overlay>& pictures);
    const int32_t* draw(int rows, const next::Drawing& d);
    void draft_step(int step);
    void require_head(int row, int n) const;

    std::unique_ptr<Model> model_;
    const Spec& s_;
    const Settings& set_;
    next::EngineFacts facts_;
    next::Device card_;
    next::Region region_, mapped_, results_;
    Work work_;
    ExpertTables tables_;
    core::KvArena rows_, keys_;   // the attention rows in RAM (--kv-resident), the indexer's keys on the card
    uint64_t tier_room_ = 0, keys_open_ = 0, granule_ = 0;
    std::unique_ptr<Experts> experts_;
    std::unique_ptr<Reader> reader_;
    std::unique_ptr<Tower> tower_;   // --vision
    Conversation c_;

    // the last window's draws
    int heads_ = 0;
    bool biased_ = false;
    kernels::SamplerParams how_;
    next::Region history_;
    int32_t* picks_ = nullptr;           // page-locked, like the two below
    int32_t* drafted_ = nullptr;
    float* drafted_lp_ = nullptr;

    // the drafter's chain: drafts asked for, steps launched, steps since the last window
    int asked_ = 0, launched_ = 0, logged_ = 0;
    int64_t steps_ = 0, steps_saved_ = 0;
    ExpertCounts told_;   // the counts work_line has told of
};

}  // namespace basalt::mistral5
