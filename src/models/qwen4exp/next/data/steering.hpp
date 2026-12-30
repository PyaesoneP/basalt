// src/models/qwen4exp/next/data/steering.hpp - control vectors: a direction for a layer's streams, added or projected out.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace basalt::qwen4exp {

/// The --control-vector* and --cvec-* flags.
struct SteeringFlags {
    std::vector<std::pair<std::string, float>> files;   ///< each with its scale
    int first = 0, last = 0;     ///< the layers steered; below 1: from the first, to the last
    bool project = false;        ///< the direction is taken out of the streams instead of added
    int single = -1;             ///< the layer whose direction all of them take, -1: each its own
    std::string error;
};

/// A control vector file's directions, by layer.
struct VectorFile {
    std::string path, made_for;
    std::vector<std::pair<int, std::vector<float>>> directions;
    float scale = 1;
};

struct Steering {
    std::vector<float> directions;   ///< [layer][width]; those of `project` have length 1
    std::vector<float> strengths;    ///< [layer]; 0: the layer is not steered
    bool project = false;
    int first = 0, last = -1;
    std::string name;                ///< what a client is told of it
    std::string error;
};

}  // namespace basalt::qwen4exp
