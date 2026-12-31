// src/models/qwen4exp/next/act/tower.cpp - see tower.hpp.
#include "models/qwen4exp/next/act/tower.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/kernels/exl3_native.hpp"
#include "basalt/log.hpp"
#include "basalt/vision/mmproj.hpp"
#include "next/act/device.hpp"
#include "next/data/memory.hpp"

#include <chrono>

namespace basalt::qwen4exp {
using next::Failure;
using next::Region;

namespace {
constexpr const char* kTag = "basalt qwen4exp";
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/// An EXL3 matrix of the projector as FP16 rows (vision::Exl3Rebuild), by the kernels that run the model's own.
bool rebuild(uint32_t type, const void* trellis, const void* suh, const void* svh, int n_in, int n_out, uint16_t* to, std::string& err) {
    namespace x = kernels::exl3n;
    if (!x::is_type((int) type) || n_in % 128 != 0 || n_out % 128 != 0) return err = "not an EXL3 matrix with sides of whole 128s", false;
    const x::BlobLayout lay = x::blob_layout((int) type, n_in, n_out);
    std::vector<uint8_t> packed(lay.bytes);
    x::pack_host((int) type, n_in, n_out, trellis, suh, svh, packed.data());
    const size_t bytes = (size_t) n_in * (size_t) n_out * 2;
    try {
        const Region blob = Region::on_card(lay.bytes, "out of device memory for a matrix"), rows = Region::on_card(bytes, "out of device memory for a matrix");
        next::check(cudaMemcpy(blob.as(), packed.data(), lay.bytes, cudaMemcpyHostToDevice), "a matrix's upload");
        x::dequant_rows((int) type, blob.as(), (uint16_t*) rows.as(), false, n_in, n_out, 0, n_out, nullptr);
        next::check(cudaMemcpy(to, rows.as(), bytes, cudaMemcpyDeviceToHost), "a matrix's read");
    } catch (const std::exception& e) {
        return err = e.what(), false;
    }
    return true;
}
}  // namespace

Tower::Tower(const core::FileRange& projector, int width) : width_(width) {
    const Clock::time_point t0 = Clock::now();
    std::string err;
    vision::Mmproj pack;
    if (projector.empty()) throw Failure("--vision: the pack has no image tower (section vision/mmproj)", true);
    if (!pack.open(projector, err) || !encoder_.stage(pack, true, err, rebuild) || !encoder_.create(err)) throw Failure("--vision: " + err);
    pack.release();
    const Patches gray = patches_of(vision::Image{2048, 2048, std::vector<uint8_t>((size_t) 2048 * 2048 * 3, 128)});
    const uint64_t bytes = room(gray.tokens());
    const Region memory = Region::on_card(bytes, "--vision: out of device memory for the image tower's first picture");
    (void) encode({gray}, memory.as());
    basalt::log::info(kTag, "image tower: %.0f MiB of weights in page-locked RAM; a picture borrows up to %.2f GiB of expert slots (%.1f s)",
                      (double) encoder_.weights_bytes() / (double) next::kMiB, (double) bytes / (double) next::kGiB, ms_since(t0) / 1e3);
}

std::vector<next::Picture> Tower::encode(const std::vector<Patches>& all, uint8_t* memory) {
    const int tokens = most_tokens(all);
    std::string err;
    if (!encoder_.attach(memory, room(tokens), tokens, err)) throw Failure("the image tower: " + (err.empty() ? "it could not be placed" : err));
    struct Placed {
        vision::CudaEncoder& encoder;
        ~Placed() { encoder.detach(); }
    } const placed{encoder_};
    std::vector<next::Picture> out;
    for (const Patches& p : all) {
        const Clock::time_point t0 = Clock::now();
        next::Picture done{p.nx(), p.ny(), {}, 0};
        if (!encoder_.encode(p.rows, p.canvas, done.rows)) throw Failure("the image tower: " + encoder_.last_error());
        if (done.rows.size() != (size_t) p.tokens() * (size_t) width_) throw Failure("the image tower's rows are not as wide as the model's");
        done.ms = ms_since(t0);
        out.push_back(std::move(done));
        core::progress_beat();
    }
    return out;
}

Patches open_picture(const next::ImageFile& file) {
    vision::Image picture;
    std::string err;
    if (!vision::decode_image(file.bytes.data(), file.bytes.size(), picture, err)) throw Failure("cannot read the image " + file.name + ": " + err, true);
    return patches_of(picture);
}

}  // namespace basalt::qwen4exp
