// src/next/act/engine.hpp - a started model as the shared code runs it: one conversation on the card, read, decoded and
// taken back to an earlier position by the position each call names.
//
// A failed call throws a Failure; one marked refused left the conversation as it was. Threads: the caller's.
#pragma once

#include "basalt/vision/video.hpp"
#include "next/act/failure.hpp"
#include "next/data/engine.hpp"
#include "next/data/options.hpp"
#include "next/data/parking.hpp"
#include "next/data/picture.hpp"
#include "next/data/traits.hpp"

#include <functional>
#include <memory>

namespace basalt::next {

/// The caller's part while a read runs.
struct ReadWatch {
    std::function<void(int64_t rows)> progress;   ///< rows read so far
    std::function<bool()> stop;                   ///< asked before each layer: end the read
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual const EngineFacts& facts() const = 0;

    /// Before a request: what the last ones taught of the experts is put to use.
    virtual void rest() {}
    /// The memory of a conversation at `pos`; what it has past that is given back when `shrink`.
    virtual void fit(int64_t pos, bool shrink) = 0;
    /// Rows [pos, pos + n) read, with memory for `total` rows from `pos` on, and the running state saved at each stop.
    /// `pictures`: all of the conversation's from now on, those before `pos` too; `n` may be 0.
    virtual void read(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<Overlay>& pictures,
                      const Stops& stops, const ReadWatch& watch) = 0;

    /// Runs rows [pos, pos + rows) and draws each: `rows` picks, valid until the next window.
    virtual const int32_t* window(const int32_t* tokens, int rows, int64_t pos, const Drawing& d) = 0;
    /// Whether the control vector applies from here on. The conversation goes on only as it began.
    virtual void steer(bool /*on*/) {}
    /// Added to the logits of the windows that follow, [vocab]; null: nothing.
    virtual void set_bias(const float* bias) = 0;
    /// Row `row` of the last window drawn again, with `bias` in place of the windows' (null: with theirs).
    virtual int32_t draw_again(int row, const float* bias) = 0;
    /// The log probabilities of `picks` for the rows from `row` on, kernels::kLogprobStride floats each.
    virtual std::vector<float> logprobs(int row, const std::vector<int32_t>& picks, int top) = 0;
    virtual std::vector<float> logits(int row) = 0;

    /// Starts the drafter after token `anchor` at `pos`, for up to `n` drafts; the card works while the caller goes on.
    virtual void draft_begin(int32_t anchor, int64_t pos, int n) = 0;
    /// The drafts, each step only while `worth` says a window can still hold the draft before it.
    virtual Drafts draft_end(const std::function<bool(const float* chance, int made, int most)>& worth) = 0;

    /// The running state of the conversation at `pos`, there on return.
    virtual void save_state(int64_t pos, uint8_t* to) = 0;
    /// The conversation at `pos` with the state saved there; its caches still hold the rows below, or do again.
    virtual void load_state(int64_t pos, const uint8_t* from) = 0;

    /// Where the rows of each cache below `pos` are, for a conversation that is parked.
    virtual std::vector<CacheRows> cache_rows(int64_t /*pos*/) const { return {}; }
    /// Copies them out, or in; done on return.
    virtual void copy_rows(const std::vector<RowCopy>& /*list*/, bool /*out*/) { throw Failure("this model's conversations are not parked"); }

    /// The pictures of these image files, as the model reads them; refused by a model that was started without them.
    virtual std::vector<Picture> encode(const std::vector<ImageFile>& files) = 0;
    /// The video file at `path`, sampled as `ask` says.
    virtual Film encode_video(const std::string& path, const vision::VideoOptions& ask);

    virtual ExpertUse expert_use() const = 0;
    virtual ExpertMemory expert_memory() const = 0;
    /// Between requests: the experts' slots leave `bytes` of the card free from now on, or as much as they can, and take back
    /// what is free beyond that.
    virtual void leave_free(uint64_t bytes) = 0;
    /// The process is about to be suspended, with as little on the card as it can: nothing else until it wakes.
    virtual void sleep() = 0;
    virtual void wake() = 0;
    /// A line for the log on the experts' work since the last one; empty when windows did none.
    virtual std::string work_line() = 0;
    /// What the run learned is written where the options say.
    virtual void save_learned(const char* why) = 0;
};

inline Film Engine::encode_video(const std::string&, const vision::VideoOptions&) { throw Failure("this model reads no video", true); }

/// A model of this build.
struct ModelEntry {
    ModelTraits traits;
    std::unique_ptr<Engine> (*open)(const Options& o) = nullptr;
};

}  // namespace basalt::next
