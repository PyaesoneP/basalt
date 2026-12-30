// src/models/qwen4exp/next/act/model.cpp - see model.hpp.
#include "models/qwen4exp/next/act/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/platform/file.hpp"
#include "models/qwen4exp/next/act/vector_file.hpp"
#include "models/qwen4exp/next/calc/ahead.hpp"
#include "models/qwen4exp/next/calc/settings.hpp"
#include "models/qwen4exp/next/calc/spec.hpp"
#include "models/qwen4exp/next/calc/steering.hpp"
#include "models/qwen4exp/next/calc/weights.hpp"
#include "models/qwen4exp/next/calc/window.hpp"
#include "models/qwen4exp/shape_meta.hpp"

#include <chrono>
#include <cstring>

namespace basalt::qwen4exp {
using next::Failure;

namespace {

/// The kernels and the CPU experts work in the shape and the experts' layout set here, before anything else asks for them.
void set_shape(const core::ModelFile& file) {
    std::string err;
    const core::Json* const kv = file.meta().get("gguf_kv");
    if (kv == nullptr) throw Failure("the pack has no gguf_kv");
    const int index = models::qwen4exp::shape_of_meta(*kv, err);
    if (index < 0) throw Failure(err);
    models::qwen4exp::active_shape_index_ref() = index;
    const Shape& s = models::qwen4exp::active_shape();
    if (!bk::cpu::expert_layout_load_text(section_text(file, "experts.layout"), s.layers, s.ne, err, s.embd, s.ff)) throw Failure(err);
    if (!bk::cpu::expert_layout().is_exl3()) return;
    const core::FileRange blobs = file.range("experts.exl3");
    if (blobs.empty()) throw Failure("the pack's experts are EXL3 but it has no experts.exl3 section");
    if (!bk::cpu::expert_layout_load_index(section_text(file, "experts.idx"), blobs.path, blobs.offset, blobs.bytes, err)) throw Failure(err);
}

std::vector<core::Hc8Entry> read_mixes(const core::ModelFile& file) {
    std::vector<uint8_t> head, table;
    std::string err;
    const core::FileRange at = file.range("hc8");
    core::Hc8Header h;
    if (at.empty() || at.bytes < sizeof h) throw Failure("the pack has no 8-bit hyper-connection matrices (section hc8)");
    if (!core::read_range(core::FileRange(at.path, at.offset, sizeof h), head, err)) throw Failure(err);
    std::memcpy(&h, head.data(), sizeof h);
    const uint64_t bytes = (uint64_t) h.n_entries * sizeof(core::Hc8Entry);
    if (std::memcmp(h.magic, "BASALTH8", sizeof h.magic) != 0 || h.version != 1 || sizeof h + bytes > at.bytes)
        throw Failure("the pack's section hc8 is of a form this engine does not read");
    if (!core::read_range(core::FileRange(at.path, at.offset + sizeof h, bytes), table, err)) throw Failure(err);
    std::vector<core::Hc8Entry> out(h.n_entries);
    std::memcpy(out.data(), table.data(), table.size());
    return out;
}

Pack open_pack(core::ModelFile& file, const std::string& path) {
    std::string err;
    if (!file.open(path, err) || !file.load_meta(err)) throw Failure(err);
    set_shape(file);
    const core::FileRange tensors = file.range("gguf"), experts = file.range("mtp/experts");
    if (tensors.empty()) throw Failure(path + " has no gguf section");
    const Pack p = read_pack({file.meta(), tensors.offset, bk::cpu::expert_layout(), section_text(file, "mtp/dense.index"),
                              file.range("mtp/dense").offset, experts.offset, experts.bytes, read_mixes(file), file.range("hc8").offset});
    if (!p.error.empty()) throw Failure(p.error);
    return p;
}

}  // namespace

std::string section_text(const core::ModelFile& file, const char* name) {
    if (file.find(name) == nullptr) return {};
    std::vector<uint8_t> bytes;
    std::string err;
    if (!file.read(name, bytes, err)) throw Failure(err);
    return {bytes.begin(), bytes.end()};
}

Model::Model(const std::string& path, const Flags& flags) : pack_(open_pack(file_, path)), settings_(read_flags(flags, pack_.spec)) {
    if (!settings_.refusal.empty()) throw Failure(settings_.refusal, true);
    const auto t0 = std::chrono::steady_clock::now();
    const bool drafts = settings_.drafts > 0;
    next::Cursor on_card, in_ram;
    plan_ = place_weights(pack_, drafts, on_card, in_ram);
    for (const std::string& why : {plan_.error, window_refusal(pack_.spec), settings_.read_ahead ? ahead_refusal(pack_.spec, plan_.at) : ""})
        if (!why.empty()) throw Failure(why);
    card_ = next::Region::on_card(on_card.at, "out of device memory for the weights");
    ram_ = next::Region::on_host(in_ram.at, next::Host::Mapped, "cannot page-lock the token embedding");
    on_card.at = card_.at(), in_ram.at = ram_.at();
    plan_ = place_weights(pack_, drafts, on_card, in_ram);
    load();
    if (!flags.steering.files.empty()) steer(flags.steering);
    basalt::log::info("basalt qwen4exp", "weights: %.2f GiB on the card, the embedding's %.2f GiB in RAM, read in %.1f s",
                      (double) card_.bytes() / (double) next::kGiB, (double) ram_.bytes() / (double) next::kGiB,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

void Model::load() {
    const WidenPlan wide = plan_widening(pack_, plan_.tensors);
    std::vector<uint8_t> values(wide.in_bytes);
    std::string err;
    core::Loader loader;
    const int fd = platform::open_fd_utf8(file_.path()), card = next::card_in_use();
    if (fd < 0) throw Failure("cannot open " + file_.path());
    const bool read = loader.prepare({card}, err) && core::place_start(loader, weight_reads(pack_, plan_, wide, values.data(), fd, card), err);
    platform::close_fd(fd);
    if (!read) throw Failure(err);
    std::vector<float> out;
    for (const Widened& v : wide.vectors) {
        out.resize((size_t) v.n);
        widen(v.tensor->widen, v.type, reinterpret_cast<const uint16_t*>(values.data() + v.in), v.n, out.data());
        next::check(cudaMemcpy(v.tensor->to, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice), "a weight's copy to the card");
    }
}

/// The control vector's directions onto the card.
void Model::steer(const SteeringFlags& flags) {
    const Spec& s = pack_.spec;
    std::vector<VectorFile> files;
    for (const auto& [path, scale] : flags.files) {
        files.push_back(read_vector(path, scale));
        if (const std::string& hint = files.back().made_for; !hint.empty() && hint != s.arch)
            basalt::log::warn("basalt qwen4exp", "%s was made for '%s', not %s", path.c_str(), hint.c_str(), s.arch.c_str());
    }
    const Steering v = steering_of(files, flags, s);
    if (!v.error.empty()) throw Failure(v.error, true);
    std::string err;
    if (!bk::cvec_upload(v.directions, v.strengths, v.project ? 0 : 1, v.first, v.last, s.width, kStreams, err)) throw Failure(err);
    int steered = 0;
    for (size_t l = 0; l < v.strengths.size(); ++l) steered += plan_.at.layers[l].steered = v.strengths[l] != 0;
    steering_ = v.name;
    basalt::log::info("basalt qwen4exp", "control vector %s: %d layers steered", v.name.c_str(), steered);
}

}  // namespace basalt::qwen4exp
