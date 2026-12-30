// src/next/calc/vocabulary.hpp - the control tokens of a pack by the names its model gives them.
#pragma once

#include "basalt/core/model_file.hpp"
#include "next/data/options.hpp"
#include "next/data/traits.hpp"

namespace basalt::next {

struct TokenIds {
    std::vector<int32_t> eos;
    int64_t turn = -1, reply_role = -1, image_pad = -1, video_pad = -1;   ///< -1: none
};

/// The options' ids, the pack's own where they name none.
TokenIds token_ids(const ModelTraits& m, const core::Json& vocabulary, const Options& o);
/// Why the options are no start of this model; empty when they are.
std::string refusal(const Options& o, const ModelTraits& m, const TokenIds& ids);

}  // namespace basalt::next
