// src/models/qwen4exp/next/data/streams.hpp - the card's streams and events by name.
#pragma once

namespace basalt::qwen4exp {

/// Windows run on kMain, with branches beside it: the last commit's remaining layers (kLazy), the n-gram rows (kNgram), an
/// attention's keys, values and indexer, a layer's shared expert, the ring for the CPU and the staged copies. The commits
/// run on kCommit, experts are copied into the VRAM tier on kFill, and the read-ahead's guess runs on kAhead. The drafter,
/// between windows, has branches of its own on two of the streams.
enum Stream {
    kMain, kCommit, kLazy, kNgram, kKeys, kValues, kIndex, kShared, kRing, kStage, kFill, kAhead, kStreamCount,
    kDraftSide = kShared, kDraftWarm = kLazy
};

enum Event {
    kLazyFork, kLazyJoin, kNgramFork, kNgramJoin, kMixerRead, kValuesOut, kIndexed, kKeysIn, kIndexQueriesOut,
    kSharedFork, kSharedJoin, kRingFork, kRingJoin, kStageFork, kStageJoin, kCommitted,
    kDraftFork, kDraftJoin, kDraftWarmFork, kDraftWarmJoin, kFilled, kEventCount
};

}  // namespace basalt::qwen4exp
