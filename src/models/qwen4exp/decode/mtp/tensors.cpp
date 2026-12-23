#include "common.hpp"
#include "basalt/kernels/exl3_native.hpp"

#include <cstdlib>

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::w16(const char* name, basalt::kernels::W16* fmt) const {
    for (const auto& t : tensors_)
        if (t.name == name && (t.kind == "bf16" || t.kind == "f16")) {
            if (fmt != nullptr) *fmt = t.kind == "f16" ? basalt::kernels::W16::F16 : basalt::kernels::W16::Bf16;
            return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
        }
    return nullptr;
}
namespace {
// the GGUF type of a projection's index kind: q8_0, or exl3_<t> (an EXL3 device blob); 0 for anything else
int mat_type(const std::string& kind) {
    if (kind == "q8_0") return GGML_Q8_0;
    if (kind.rfind("exl3_", 0) == 0) {
        const int t = std::atoi(kind.c_str() + 5);
        return basalt::kernels::exl3n::is_type(t) ? t : 0;
    }
    return 0;
}
}  // namespace
MtpDrafter::Mat MtpDrafter::mat(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name) {
            const int type = mat_type(t.kind);
            if (type != 0) return Mat{type, dense_ + t.off};
        }
    return Mat{};
}
uint64_t MtpDrafter::mat_bytes(const Mat& m, int64_t n_in, int64_t n_out) {
    if (basalt::kernels::exl3n::is_type(m.type)) return basalt::kernels::exl3n::blob_layout(m.type, n_in, n_out).bytes;
    return (uint64_t) n_out * (uint64_t) (n_in / 32) * 34;   // Q8_0
}
MtpDrafter::ExpertForm MtpDrafter::expert_form(const std::vector<Tensor>& tensors, const ModelGeometry& g) {
    for (const Tensor& t : tensors)
        if (t.name == "experts") {
            const int type = mat_type(t.kind);
            if (basalt::kernels::exl3n::is_type(type) && t.rows == g.n_ff && t.cols == g.n_embd) return ExpertForm{type, t.bytes};
            return ExpertForm{-1, 0};   // a form this engine does not read
        }
    return ExpertForm{0, basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff)};
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return (t.kind == "bf16" || t.kind == "f16") && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t dense = files.dense.size();
    std::vector<Tensor> tensors;
    if (!parse_index(files.index, tensors, err)) return false;
    if (basalt::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t) || t.name == "experts") continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    const ExpertForm ef = expert_form(tensors, g);
    if (ef.type < 0) { err = "mtp: the index's experts row names a form this engine does not read"; return false; }
    out = dense + (uint64_t) g.n_expert * ef.blob;
    return true;
}

ModelGeometry MtpDrafter::draft_geometry(const MtpFiles& files, const ModelGeometry& g) {
    ModelGeometry d = g;
    std::vector<Tensor> tensors;
    std::string err;
    const uint64_t blob = parse_index(files.index, tensors, err) ? expert_form(tensors, g).blob : 0;
    if (blob > 0 && files.experts.size() >= blob) d.n_expert = (int64_t) (files.experts.size() / blob);
    return d;
}

}
