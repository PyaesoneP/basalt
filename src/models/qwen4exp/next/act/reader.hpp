// src/models/qwen4exp/next/act/reader.hpp - a long prompt read layer by layer: the programs of calc/read, group after group.
//
// The chunks' buffers and the ring their experts pass through lie in slots borrowed from the VRAM tier for the length of a
// read. From kWholeLayers rows on a layer's experts are on their way before its rows ask for them, else once they have.
//
// Threads: the caller's, beside the experts' and the n-gram rows'.
#pragma once

#include "models/qwen4exp/next/act/experts.hpp"
#include "models/qwen4exp/next/act/model.hpp"
#include "models/qwen4exp/next/act/ngram_slices.hpp"
#include "models/qwen4exp/next/calc/read.hpp"
#include "models/qwen4exp/next/calc/read_sizes.hpp"
#include "next/act/engine.hpp"
#include "next/act/expert_stream.hpp"
#include "next/act/waiting_rows.hpp"
#include "next/calc/read_plan.hpp"

#include <vector>

namespace basalt::qwen4exp {

class Reader {
public:
    Reader(next::Device& card, Experts& experts, Ngrams& ngrams, const Model& model);
    ~Reader();

    /// How a read of `n` rows would go now.
    ReadSizes sizes(int64_t n) const { return read_sizes(model_.spec(), model_.settings(), n, experts_.tiers().slot_bytes(), experts_.tiers().on_drive_alone()); }

    struct Job {
        const int32_t* tokens = nullptr;
        int64_t rows = 0, pos = 0;
        int64_t drafted_from = 0;    ///< the first position a draft after the prompt attends to
        Past past = kNoPast;         ///< the two tokens before
        float* last = nullptr;       ///< [hyper] on the card, for the last row's streams (null: no drafter)
        std::vector<next::Overlay> pictures;
    };
    /// Reads the rows: the caches and the running state are then at the read's end.
    void read(const Card& c, const Job& job, const next::Stops& stops, const next::ReadWatch& watch);

private:
    struct Pass;   // one group
    void open_ngrams(std::vector<Pass>& passes);
    void run_group(const Pass& g, const next::ReadWatch& watch);
    void run_layer(const Pass& g, int layer, size_t chunk);
    void run_ngrams(const Pass& g, const ChunkAt& at, int slice);
    void run_experts(const Pass& g, int layer, const ChunkAt& at, bool last);
    void run_drafter(const Pass& g, const ChunkAt& at);
    void feed_whole();
    int64_t feed(int layer, const std::vector<int>& experts, std::vector<next::Blob>& blobs);
    void close();

    next::Device& card_;
    Experts& experts_;
    const Model& model_;
    const Spec& s_;
    bk::RowBlas blas_;
    ReadBuffers b_;
    next::Region mapped_;
    ReadExchange io_;
    next::ExpertStream stream_;
    int64_t ring_holds_ = 0;            // the entries in a row it has room for
    next::WaitingRows waiting_;
    NgramSlices slices_;
    std::vector<int64_t> entry_of_;     // [layer][expert] its entry in the stream, or -1
    std::vector<uint32_t> routed_;      // [layer][expert] the read's rows that go to it
    std::vector<int64_t> layer_end_;    // [layer] the entry after its last
    bool normed_ = false;               // the last program left the next read's norm
};

}  // namespace basalt::qwen4exp
