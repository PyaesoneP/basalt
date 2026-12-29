// include/basalt/program/gpu_select.hpp - which GPU a run uses.
//
// The `gpu` setting means the same in the server, the engine, basalt-bench and basalt-probe: one card's number, the first
// visible card when unset (one warning names the others when there are any). Cards are numbered as nvidia-smi numbers
// them; under CUDA_VISIBLE_DEVICES the numbers count within that list. The choice is made before any CUDA call and
// narrows CUDA_VISIBLE_DEVICES to the chosen card, so the engine always runs on device 0. The decisions are pure
// functions over a card table.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program {

/// One card this process can see.
struct GpuCard {
    std::string token;              ///< its CUDA_VISIBLE_DEVICES spelling: an nvidia-smi number or a UUID
    int smi = -1;                   ///< its nvidia-smi number; -1 when unknown
    std::string name;               ///< "RTX 5090"; empty when unknown
    int cc_major = 0, cc_minor = 0; ///< compute capability; 0 when unknown
};

/// Whether this build's kernels run on the card: its compute capability, or unknown (nothing to check against).
bool gpu_supported(const GpuCard& c);

/// "GPU 1 (RTX 5060 Ti)": the visible number the user types, and the name when known.
std::string gpu_label(const std::vector<GpuCard>& visible, int index);

/// The card a run uses, as an index into the visible table.
struct GpuChoice {
    int card = -1;                  ///< -1: no run
    std::string warning;            ///< unset with more cards visible
    std::string error;              ///< why there is no run
};

/// The choice for the setting's text ("" when unset) over the visible cards. `known` is false when the cards could not be
/// listed (no management library and no CUDA_VISIBLE_DEVICES): a number is then taken as given.
GpuChoice choose_gpu(const std::string& text, const std::vector<GpuCard>& visible, bool known = true);

/// The visible cards: CUDA_VISIBLE_DEVICES when set (integers read as nvidia-smi numbers), else every card the NVIDIA
/// management library lists, with what that library says about each. `known` false: neither was available.
std::vector<GpuCard> visible_gpus(bool& known);

/// Narrows this process's CUDA view to card `index` of `visible`; children inherit it. Call before any CUDA call.
void apply_gpu(const std::vector<GpuCard>& visible, int index);

/// What a start would run, beside its card, for --gpu-plan.
struct StartPlan {
    std::string arch;               ///< the model's architecture; empty: no model given, only the card is printed
    std::string model_name;
    std::string quality_flags;
    int quality_window = 1;
    int spec = 0;                   ///< the verify window
    int64_t max_context = 0;
    std::string lossy;              ///< the flags given that change the model's output, comma separated
};

/// The choice as one JSON line (the engine's --gpu-plan answer, read by the server).
std::string gpu_plan_json(const std::vector<GpuCard>& visible, const GpuChoice& c, const StartPlan& plan = {});

/// For a launcher (basalt-bench, basalt-probe): resolves the setting, prints its warning under `label` and narrows the
/// environment the engine inherits, where the chosen card is GPU 0. False with `err` set when it cannot run.
bool select_gpu(const std::string& text, const char* label, std::string& err);

}  // namespace basalt::program
