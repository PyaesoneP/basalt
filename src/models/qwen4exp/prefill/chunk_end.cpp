#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::finish() {
    if (!ple_land()) return false;   // a pass that ends before layer 1: the rows land anyway, the next gather starts
    if (issuer.joinable()) {
        issuer.join();
        owner.stats_.ms_experts_host += iss_ms;
        owner.stats_.experts_streamed += iss_streamed;
        owner.stats_.experts_dma += iss_dma;
    }
    owner.stats_.tokens += T;
    core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
    if (owner.lm_out_ != nullptr && owner.pass_le_ == g.n_layers && owner.on_chunk_rows) {
        // the last layer's pass: the chunk's final rows to their consumer, in order (its stream synchronized)
        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!owner.on_chunk_rows(m.R, T, p0, err)) return false;
    }
    if (owner.lm_out_ != nullptr) {   // a layer-major pass: the chunk's rows wait in host memory for the next layer
        if (cudaMemcpyAsync(owner.lm_out_ + (size_t) c0 * D, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) !=
            cudaSuccess) {
            err = std::string("prefill: a layer-major pass's rows: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;   // reported once the group's last layer is read (Prefill::run_layer_major)
    }
    if (owner.on_chunk) {
        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!owner.on_chunk(m.R, T, p0, err)) return false;
    }
    return true;
}

}  // namespace basalt::prefill
