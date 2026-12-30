// src/models/qwen4exp/next/act/session.hpp - the Qwen4 family's engine: one conversation on the card.
//
// The position a call starts at says how many of the last window's rows are kept (calc/conversation). Those are committed to
// the running state beside what follows: the DeltaNet layers after the first only once the next window is there to take
// them, or something else needs the state.
//
// Threads: the caller's alone, which serves the experts too; the n-gram table and the experts have theirs.
#pragma once

#include "models/qwen4exp/next/act/ahead.hpp"
#include "models/qwen4exp/next/act/experts.hpp"
#include "models/qwen4exp/next/act/model.hpp"
#include "models/qwen4exp/next/act/ngrams.hpp"
#include "models/qwen4exp/next/act/reader.hpp"
#include "models/qwen4exp/next/act/tower.hpp"
#include "models/qwen4exp/next/calc/ahead.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/calc/state.hpp"
#include "models/qwen4exp/next/data/card.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/act/draws.hpp"
#include "next/act/engine.hpp"

#include <memory>

namespace basalt::qwen4exp {

class Session final : public next::Engine {
public:
    Session(std::unique_ptr<Model> model, next::ExpertStart experts);
    ~Session() override;

    const next::EngineFacts& facts() const override { return facts_; }
    void rest() override { experts_->tiers().rerank_ram(); }
    void fit(int64_t pos, bool shrink) override { caches_.fit(pos, shrink); }
    void read(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<next::Overlay>& pictures,
              const next::Stops& stops, const next::ReadWatch& watch) override;

    next::Drawn window(const int32_t* tokens, int rows, int64_t pos, const next::Drawing& d) override;
    void steer(bool on) override;
    void set_bias(const float* bias) override { draws_.set_bias(bias); }
    int32_t draw_again(int row, const float* bias) override { return draws_.again(row, bias); }
    std::vector<float> logprobs(int row, const std::vector<int32_t>& picks, int top) override { return draws_.logprobs(row, picks, top); }
    std::vector<float> logits(int row) override { return draws_.logits(row); }

    void draft_begin(int32_t anchor, int64_t pos, int n) override;
    next::Drafts draft_end(const std::function<bool(const float* chance, int made, int most)>& worth) override;

    void save_state(int64_t pos, uint8_t* to) override;
    void load_state(int64_t pos, const uint8_t* from) override;
    std::vector<next::CacheRows> cache_rows(int64_t pos) const override { return rows_of(s_, set_, work_.state, pos); }
    void copy_rows(const std::vector<next::RowCopy>& list, bool out) override;

    std::vector<next::Picture> encode(const std::vector<next::ImageFile>& files) override;
    next::Film encode_video(const std::string& path, const vision::VideoOptions& ask) override;

    next::ExpertUse expert_use() const override;
    std::string work_line() override;
    next::ExpertMemory expert_memory() const override { return experts_->tiers().memory(); }
    void leave_free(uint64_t bytes) override;
    void sleep() override;
    void wake() override { caches_.wake(set_.reserve, least_tier_); }
    void save_learned(const char* why) override { experts_->save_profile(why); }

private:
    void lay_memory();
    void open_caches();
    void open_ahead();
    Card card() const { return {s_, model_->weights(), work_.state, work_.records, experts_->tables(), io_, set_.rope, set_.routes, blocks_, set_.read_ahead}; }

    void place(const std::vector<next::Overlay>& pictures);
    std::vector<next::Picture> encode(const std::vector<Patches>& all);

    void settle_at(int64_t pos);
    void commit(int kept);
    void follow_commit();
    void finish_commit();
    void catch_up(int32_t next);
    next::Drawn forward(const std::vector<int32_t>& tokens, int64_t pos, bool drawn);
    next::Drawn launch(const std::vector<int32_t>& tokens, int64_t pos, bool drawn);
    void draft_step(int step);
    void read_layers(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<next::Overlay>& pictures,
                     const next::Stops& stops, const next::ReadWatch& watch);

    std::unique_ptr<Model> model_;
    const Spec& s_;
    const Settings& set_;
    next::EngineFacts facts_;
    uint64_t least_tier_ = 0;   // bytes of the VRAM tier a prompt chunk borrows at least
    int blocks_ = 0;
    next::Device card_;
    next::Draws draws_;
    Ngrams ngrams_;
    std::unique_ptr<Tower> tower_;    // --vision
    next::Region region_, mapped_;
    Work work_;
    AheadScratch guess_;
    ExpertTables tables_;
    Exchange io_;
    next::CacheRoom caches_;
    std::unique_ptr<Experts> experts_;
    std::unique_ptr<Ahead> ahead_;    // --read-ahead gpu
    std::unique_ptr<Reader> reader_;

    next::Conversation c_;
    Past past_ = kNoPast;             // the two tokens before c_.pos
    std::vector<int32_t> places_;     // State::places as on the card
    std::vector<int32_t> last_;       // the last window's tokens
    int32_t commits_ = 0;             // launched; the last one's number
    bool late_ = false;               // its later layers are still to be done
    /// The rows the drafter has not seen: the last window's kept ones, whose streams are still there.
    struct Behind {
        int64_t pos = 0;
        std::vector<int32_t> after;   // the token after each but the last
        int rows = 0;
    } behind_;

    int asked_ = 0, launched_ = 0;    // the drafter's chain: drafts asked for, steps launched
    Past draft_past_ = kNoPast;       // the two tokens before the next draft
    int64_t steps_ = 0, steps_saved_ = 0;
    next::ExpertCounts told_;         // the counts work_line has told of
};

}  // namespace basalt::qwen4exp
