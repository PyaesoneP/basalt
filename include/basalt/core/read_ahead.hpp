// basalt/core/read_ahead.hpp - the read-ahead's pick rule on a later layer's predicted router logits.
#pragma once

#include <cstdint>
#include <functional>

namespace basalt::core {

/// An expert is read ahead when some token's predicted logit for it beats that token's predicted k-th logit by this.
constexpr float kReadAheadMargin = 0.1f;
/// At most this many experts of a layer are read ahead.
constexpr int kReadAheadMost = 32;
/// A layer is predicted this many layers before it: one layer ahead leaves the drive no time.
constexpr int kReadAheadLead = 2;

/// The read-ahead's pick from predicted router logits z [n_tok][n_expert]: the experts some token's logit puts at least
/// `margin` above that token's k-th, at most `most`, the largest lead first, none `skip(e)` turns down.  Returns the
/// count written to `out`.
int read_ahead_pick(const float* z, int64_t n_tok, int n_expert, int k, float margin,
                    const std::function<bool(int)>& skip, int32_t* out, int most);

}  // namespace basalt::core
