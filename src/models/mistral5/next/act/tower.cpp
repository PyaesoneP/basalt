// src/models/mistral5/next/act/tower.cpp - see tower.hpp.
#include "models/mistral5/next/act/tower.hpp"

#include "basalt/kernels/blas.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/next/calc/weights.hpp"
#include "models/mistral5/next/data/streams.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/program.hpp"

#include <chrono>
#include <cstring>
#include <future>

namespace basalt::mistral5 {
using next::Failure;
using next::on;
using next::Program;
using next::Way;

Tower::Tower(next::Device& card, const Model& model) : card_(card), model_(model), s_(model.spec()) {
    std::vector<Placed> ends;
    if (const std::string why = missing_weight(model.pack(), tower_tensors(s_)); !why.empty()) throw Failure("--vision: " + why);
    layer_bytes_ = next::measure([&](next::Cursor& c) { (void) place_layer(s_, 0, c, ends); });
    ends_bytes_ = next::measure([&](next::Cursor& c) { (void) place_ends(s_, c, ends); });
    ram_ = next::Region::on_host(2 * layer_bytes_ + ends_bytes_, next::Host::Pinned, "cannot page-lock the image tower's buffers");
    next::Cursor at{ram_.at() + 2 * layer_bytes_};
    ends.clear();
    (void) place_ends(s_, at, ends);
    read(ends);
    blas_ = kernels::blas_open();
    if (blas_ == nullptr) throw Failure("--vision: cuBLAS does not start");
    basalt::log::info("basalt mistral5", "vision tower: %d layers of width %d, %.2f GB of BF16 read from the pack per picture through "
                      "%.0f MiB of pinned buffers", s_.vision.layers, s_.vision.width, (double) s_.vision.layers * (double) layer_bytes_ / 1e9,
                      2.0 * (double) layer_bytes_ / (double) next::kMiB);
}

Tower::~Tower() { kernels::blas_close(blas_); }

void Tower::read(const std::vector<Placed>& tensors) const {
    for (const Placed& t : tensors) {
        const Tensor& from = model_.pack().tensors.at(t.name);
        if (!platform::pread_all(model_.fd(), t.to, from.bytes, from.offset)) throw Failure("cannot read the pack's " + t.name);
    }
}

std::vector<float> Tower::embedding(int token) const {
    std::vector<float> row((size_t) s_.width);
    const uint16_t* const from = model_.weights().embedding + (int64_t) token * s_.width;
    for (size_t i = 0; i < row.size(); ++i) {
        const uint32_t bits = (uint32_t) from[i] << 16;
        std::memcpy(&row[i], &bits, 4);
    }
    return row;
}

uint64_t Tower::room(const vision::Image& picture) const {
    return next::measure([&](next::Cursor& c) { (void) lay_tower(s_, patch_grid(s_.vision, picture.w, picture.h), c); });
}

next::Picture Tower::encode(const vision::Image& picture, uint8_t* memory) {
    const auto t0 = std::chrono::steady_clock::now();
    const PatchGrid g = patch_grid(s_.vision, picture.w, picture.h);
    const std::vector<float> planes = planes_of(vision::resize_bicubic_to(picture, g.x * s_.vision.patch, g.y * s_.vision.patch));
    next::Cursor at{(uint64_t) memory};
    const TowerWork w = lay_tower(s_, g, at);
    Program first;
    on(first).copy((void*) w.ends.patch.w, ram_.as() + 2 * layer_bytes_, ends_bytes_, Way::HostToCard);
    on(first).copy(w.planar, planes.data(), planes.size() * 4, Way::HostToCard);
    card_.run(first);
    card_.run(first_program(s_, w, g, blas_));

    const auto place = [&](int l) { return ram_.at() + (uint64_t) (l & 1) * layer_bytes_; };
    const auto load = [&](int l) {
        card_.reach(kRowsIn0 + (l & 1));   // the layer before it in this buffer is on the card
        next::Cursor c{place(l)};
        std::vector<Placed> tensors;
        (void) place_layer(s_, l, c, tensors);
        read(tensors);
    };
    std::future<void> loaded = std::async(std::launch::async, load, 0);
    for (int l = 0; l < s_.vision.layers; ++l) {
        loaded.get();
        const int b = l & 1;
        Program in;
        on(in, kRowsIn).wait(kComputed0 + b);
        on(in, kRowsIn).copy((void*) w.layer[b].attn_norm, (const void*) place(l), layer_bytes_, Way::HostToCard);
        on(in, kRowsIn).signal(kRowsIn0 + b);
        on(in).wait(kRowsIn0 + b);
        card_.run(in);
        if (l + 1 < s_.vision.layers) loaded = std::async(std::launch::async, load, l + 1);
        card_.run(layer_program(s_, w, g, b, blas_));
        Program done;
        on(done).signal(kComputed0 + b);
        card_.run(done);
    }
    std::vector<float> rows((size_t) g.patches() / 4 * (size_t) s_.width);
    card_.run(last_program(s_, w, g, blas_));
    Program out;
    on(out).copy(rows.data(), w.out, rows.size() * 4, Way::CardToHost);
    card_.run(out);
    card_.finish(kMain);
    next::Picture p = with_breaks(rows, g, embedding(s_.vision.break_token), embedding(s_.vision.end_token));
    p.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt mistral5", "%dx%d picture: %dx%d tokens with its breaks, %.0f ms", picture.w, picture.h, p.nx, p.ny, p.ms);
    return p;
}

vision::Image open_picture(const next::ImageFile& file) {
    vision::Image picture;
    std::vector<uint8_t> alpha;
    std::string err;
    if (!vision::decode_image(file.bytes.data(), file.bytes.size(), picture, err, vision::kMaxImagePixels, &alpha))
        throw Failure(file.name + ": " + err, true);
    over_white(picture, alpha);
    return picture;
}

}  // namespace basalt::mistral5
