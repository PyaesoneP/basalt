// src/models/mistral5/next/act/model.cpp - see model.hpp.
#include "models/mistral5/next/act/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/next/calc/settings.hpp"
#include "models/mistral5/next/calc/spec.hpp"
#include "models/mistral5/next/calc/weights.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::mistral5 {
using next::Failure;

namespace {

Pack open_pack(core::ModelFile& file, const std::string& path) {
    std::string err;
    std::vector<uint8_t> layout;
    if (!file.open(path, err) || !file.load_meta(err) || !file.read("experts.layout", layout, err)) throw Failure(err);
    const core::FileRange tensors = file.range("gguf");
    if (tensors.empty()) throw Failure(path + " has no gguf section");
    Pack p = read_pack(file.meta(), tensors.offset, std::string(layout.begin(), layout.end()));
    if (!p.error.empty()) throw Failure(p.error);
    return p;
}

int card_in_use() {
    int card = 0;
    next::check(cudaGetDevice(&card), "no card");
    return card;
}

}  // namespace

Model::Model(const std::string& path, const Flags& flags) : pack_(open_pack(file_, path)), settings_(read_flags(flags, pack_.spec)) {
    if (!settings_.refusal.empty()) throw Failure(settings_.refusal, true);
    const auto t0 = std::chrono::steady_clock::now();
    next::Cursor on_card, in_ram;
    (void) place_weights(pack_, settings_.drafts > 0, on_card, in_ram);
    card_ = next::Region::on_card(on_card.at, "out of device memory for the weights");
    ram_ = next::Region::on_host(in_ram.at, next::Host::Mapped, "cannot page-lock the token embedding");
    on_card.at = card_.at(), in_ram.at = ram_.at();
    plan_ = place_weights(pack_, settings_.drafts > 0, on_card, in_ram);
    if (const std::string why = missing_weight(pack_, plan_.tensors); !why.empty()) throw Failure(why);
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) throw Failure("cannot open " + path);
    std::string err;
    core::Loader loader;
    if (!loader.prepare({card_in_use()}, err) || !core::place_start(loader, weight_reads(pack_, plan_.tensors, fd_, card_in_use(), true), err))
        throw Failure(err);
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, the embedding's %.2f GiB in RAM, read in %.1f s",
                      (double) card_.bytes() / (double) next::kGiB, (double) ram_.bytes() / (double) next::kGiB,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

Model::~Model() {
    if (fd_ >= 0) platform::close_fd(fd_);
}

void Model::head_back(next::Device& card) {
    if (!head_lent_) return;
    card.finish(0);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Placed> head;
    std::copy_if(plan_.tensors.begin(), plan_.tensors.end(), std::back_inserter(head), [](const Placed& t) { return t.name == "output"; });
    std::string err;
    core::Loader loader;
    if (!loader.run(weight_reads(pack_, head, fd_, card_in_use(), false), err)) throw Failure("reading the head back: " + err);
    head_lent_ = false;
    basalt::log::info("basalt mistral5", "the head read back from the pack in %.2f s",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace basalt::mistral5
