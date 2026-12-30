// src/models/qwen4exp/next/act/ahead.cpp - see ahead.hpp.
#include "models/qwen4exp/next/act/ahead.hpp"

#include "basalt/core/read_ahead.hpp"
#include "basalt/log.hpp"
#include "models/qwen4exp/next/data/streams.hpp"

namespace basalt::qwen4exp {

Ahead::Ahead(next::Device& card, core::FileExpertSource& src, AheadModel model, int most_rows)
    : card_(card), src_(src), m_(std::move(model)),
      scores_(next::Region::on_host((uint64_t) most_rows * (uint64_t) m_.experts * sizeof(float), next::Host::Pinned, "cannot page-lock the read-ahead's scores")),
      picks_(core::kReadAheadMost), thread_([this] { listen(); }) {}

Ahead::~Ahead() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
}

void Ahead::open(int rows) {
    const std::lock_guard<std::mutex> lock(window_mu_);
    rows_ = failed_ ? 0 : rows;
}

void Ahead::close() {
    const std::lock_guard<std::mutex> lock(window_mu_);
    rows_ = 0;
}

void Ahead::look(int layer) {
    if (layer + core::kReadAheadLead >= m_.layers) return;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (asked_ >= 0) return;
        asked_ = layer;
    }
    cv_.notify_one();
}

void Ahead::listen() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        cv_.wait(lock, [&] { return stop_ || asked_ >= 0; });
        if (stop_) return;
        const int layer = asked_;
        lock.unlock();
        guess(layer);
        lock.lock();
        asked_ = -1;
    }
}

void Ahead::guess(int layer) {
    const int to = layer + core::kReadAheadLead;
    int n = 0;
    {
        const std::lock_guard<std::mutex> window(window_mu_);
        if (rows_ == 0) return;
        try {
            card_.use_here();
            card_.run(m_.program(layer, rows_, scores_.as<float>()));
            card_.finish(kAhead);
        } catch (const std::exception& e) {
            basalt::log::warn("basalt qwen4exp", "read-ahead is off from here on: %s", e.what());
            failed_ = true, rows_ = 0;
            return;
        }
        n = core::read_ahead_pick(scores_.as<float>(), rows_, m_.experts, m_.used, core::kReadAheadMargin,
                                  [&](int e) { return m_.held(to, e); }, picks_.data(), core::kReadAheadMost);
    }
    if (n > 0) src_.read_ahead(to, picks_.data(), n);
}

}  // namespace basalt::qwen4exp
