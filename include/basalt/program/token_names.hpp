// include/basalt/program/token_names.hpp - special-token names shared by model entries and text forms.
#pragma once

#include <string>
#include <vector>

namespace basalt::program {

/// The texts of a model's own tokens in its pack vocabulary.
struct TokenNames {
    std::vector<std::string> eos;
    std::string turn;
    std::string image_pad;
    std::string video_pad;
    /// The role after `turn` that opens the model's reply; empty means no separate reply role.
    std::string reply_role;
};

}  // namespace basalt::program
