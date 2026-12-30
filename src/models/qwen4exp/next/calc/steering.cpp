// src/models/qwen4exp/next/calc/steering.cpp - see steering.hpp.
#include "models/qwen4exp/next/calc/steering.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <numeric>
#include <sstream>

namespace basalt::qwen4exp {
namespace {

template <class T>
bool number(std::string_view text, T& to) {
    const auto r = std::from_chars(text.data(), text.data() + text.size(), to);
    return !text.empty() && r.ec == std::errc() && r.ptr == text.data() + text.size();
}

/// FILE:SCALE, FILE:SCALE, ...: a file's name may have colons of its own.
void read_scaled(const std::string& list, SteeringFlags& f) {
    std::istringstream items(list);
    for (std::string item; std::getline(items, item, ',');) {
        const size_t colon = item.rfind(':');
        float scale = 0;
        if (colon == std::string::npos || colon == 0 || !number(std::string_view(item).substr(colon + 1), scale))
            f.error = "--control-vector-scaled: expected FILE:SCALE, got '" + item + "'";
        else f.files.push_back({item.substr(0, colon), scale});
    }
}

}  // namespace

SteeringFlags steering_flags(const next::Options& o) {
    SteeringFlags f;
    for (const std::string& file : o.control_vectors) f.files.push_back({file, 1.0f});
    for (const std::string& list : o.control_vectors_scaled) read_scaled(list, f);
    if (const auto& range = o.control_vector_layers; !range.empty() && (!number(range[range.size() - 2], f.first) || !number(range.back(), f.last)))
        f.error = "--control-vector-layer-range: expected two layers";
    f.project = o.cvec_mode == "project";
    if (o.cvec_dir.starts_with("single:")) {
        if (!number(std::string_view(o.cvec_dir).substr(7), f.single) || f.single < 0) f.error = "--cvec-dir " + o.cvec_dir + ": no such layer";
    } else if (o.cvec_dir != "per-layer") {
        f.error = "--cvec-dir " + o.cvec_dir + ": per-layer or single:L";
    }
    return f;
}

Steering steering_of(const std::vector<VectorFile>& files, const SteeringFlags& f, const Spec& s) {
    const auto layers = (int) s.layers.size();
    const auto width = (size_t) s.width;
    Steering out;
    std::vector<std::vector<float>> given((size_t) layers);
    for (const VectorFile& file : files) {
        bool any = false;
        for (const auto& [layer, direction] : file.directions) {
            if (layer < 1 || layer >= layers) continue;
            if (direction.size() != width) return out.error = file.path + ": a direction is not of " + std::to_string(width) + " values", out;
            std::vector<float>& to = given[(size_t) layer];
            to.resize(width);
            for (size_t i = 0; i < width; ++i) to[i] += file.scale * direction[i];
            any = true;
        }
        if (!any) return out.error = file.path + ": it has no direction for a layer of this model", out;
    }
    out.project = f.project;
    out.first = std::max(1, f.first), out.last = f.last < 1 || f.last >= layers ? layers - 1 : f.last;
    out.directions.resize((size_t) layers * width), out.strengths.resize((size_t) layers);
    const int single = f.project ? f.single : -1;
    for (int l = out.first; l <= out.last; ++l) {
        const int from = single >= 0 ? single : l;
        if (from >= layers || given[(size_t) from].empty()) continue;
        const std::vector<float>& d = given[(size_t) from];
        const double length = std::sqrt(std::accumulate(d.begin(), d.end(), 0.0, [](double sum, float x) { return sum + (double) x * x; }));
        if (f.project && length <= 0) continue;
        out.strengths[(size_t) l] = f.project ? (float) length : 1.0f;
        std::transform(d.begin(), d.end(), out.directions.begin() + (std::ptrdiff_t) ((size_t) l * width),
                       [&](float x) { return f.project ? (float) (x / length) : x; });
    }
    if (std::ranges::all_of(out.strengths, [](float x) { return x == 0; }))
        out.error = "the control vector has no direction for layers " + std::to_string(out.first) + " to " + std::to_string(out.last);
    out.name = std::string(f.project ? "project:" : "add:") + std::to_string(out.first) + "-" + std::to_string(out.last) +
               (single >= 0 ? ":single" + std::to_string(single) : "");
    return out;
}

}  // namespace basalt::qwen4exp
