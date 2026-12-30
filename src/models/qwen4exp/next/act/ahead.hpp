// src/models/qwen4exp/next/act/ahead.hpp - the read-ahead: the experts a later layer will likely route to are read from the
// drive while the CPU computes a layer's, so the drive has work ahead of the layers.
//
// Threads: one that runs the guess (calc/ahead) on a stream of its own, picks from it and asks the source for the blobs. The
// rest runs on the thread that serves the window; look() costs it a wake.
#pragma once

#include "basalt/core/file_expert_source.hpp"
#include "next/act/device.hpp"

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::qwen4exp {

struct AheadModel {
    int layers = 0, experts = 0, used = 0;
    /// The guess from `layer` of a window of `rows` rows, into `scores` in page-locked RAM.
    std::function<next::Program(int layer, int rows, float* scores)> program;
    /// Whether the card holds the expert.
    std::function<bool(int layer, int expert)> held;
};

class Ahead {
public:
    Ahead(next::Device& card, core::FileExpertSource& src, AheadModel model, int most_rows);
    ~Ahead();
    Ahead(const Ahead&) = delete;
    Ahead& operator=(const Ahead&) = delete;

    /// A window of `rows` rows is about to run.
    void open(int rows);
    /// It has routed `layer`. Dropped while the last guess is still being made.
    void look(int layer);
    /// Before the window's buffers change: no guess reads them any more.
    void close();

private:
    void listen();
    void guess(int layer);

    next::Device& card_;
    core::FileExpertSource& src_;
    AheadModel m_;
    next::Region scores_;
    std::mutex window_mu_;   // held while a guess reads the window
    int rows_ = 0;           // 0: no window
    std::mutex mu_;
    std::condition_variable cv_;
    int asked_ = -1;
    bool stop_ = false, failed_ = false;
    std::vector<int32_t> picks_;
    std::thread thread_;
};

}  // namespace basalt::qwen4exp
