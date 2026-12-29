#include "gpu.hpp"

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace basalt::program::cli {

std::optional<int> select_gpu(const CommonOptions& o) {
    bool known = false;
    const std::vector<GpuCard> visible = visible_gpus(known);
    const GpuChoice choice = choose_gpu(o.gpu, visible, known);
    if (o.gpu_plan) {
        StartPlan plan{o.arch, o.model_name, o.quality_flags, o.quality_window, o.plan_spec, o.max_context, {}};
        for (const auto& f : o.lossy) plan.lossy += (plan.lossy.empty() ? "" : ",") + f.flag;
        std::printf("%s\n", gpu_plan_json(visible, choice, plan).c_str());
        return choice.error.empty() ? 0 : 2;
    }
    if (!choice.error.empty()) { basalt::log::error("basalt", "%s", choice.error.c_str()); return 2; }
    if (!choice.warning.empty()) basalt::log::warn("basalt", "%s", choice.warning.c_str());
    apply_gpu(visible, choice.card);
    int seen = 0;
    if (cudaGetDeviceCount(&seen) != cudaSuccess || seen < 1) {
        basalt::log::error("basalt", "%s: CUDA does not see it", gpu_label(visible, choice.card).c_str());
        return 2;
    }
    int drv = 0, rt = 0;
    (void) cudaDriverGetVersion(&drv);
    (void) cudaRuntimeGetVersion(&rt);
    basalt::log::info("basalt", "system: %s, CUDA driver %d.%d / runtime %d.%d", basalt::platform::host_os_name().c_str(),
                      drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
    basalt::log::info("basalt", "%s", gpu_label(visible, choice.card).c_str());
    // the mapped wait-abort word, before the load claims VRAM and pinned RAM
    (void) basalt::kernels::wait_abort_try_init();
    return std::nullopt;
}

}  // namespace basalt::program::cli
