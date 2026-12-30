// src/models/qwen4exp/next/act/vector_file.cpp - see vector_file.hpp.
#include "models/qwen4exp/next/act/vector_file.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "next/act/failure.hpp"

#include <cstdlib>

namespace basalt::qwen4exp {

VectorFile read_vector(const std::string& path, float scale) {
    constexpr const char* kDirection = "direction.";
    constexpr int kFloat32 = 0;   // ggml's number for it
    VectorFile out{path, {}, {}, scale};
    try {
        GgufFile file(path);
        const MetaValue *const arch = file.get("general.architecture"), *const hint = file.get("controlvector.model_hint");
        if (arch == nullptr || arch->s != "controlvector") throw next::Failure(path + " is no control vector GGUF", true);
        if (hint != nullptr) out.made_for = hint->s;
        for (const TensorInfo& t : file.tensors()) {
            if (!t.name.starts_with(kDirection)) continue;
            if (t.type != kFloat32) throw next::Failure(path + ": " + t.name + " is not of 32-bit floats", true);
            const auto* const at = reinterpret_cast<const float*>(file.tensor_data(t));
            out.directions.push_back({std::atoi(t.name.c_str() + std::string(kDirection).size()), {at, at + t.elements()}});
        }
    } catch (const next::Failure&) {
        throw;
    } catch (const std::exception& e) {
        throw next::Failure(e.what(), true);
    }
    return out;
}

}  // namespace basalt::qwen4exp
