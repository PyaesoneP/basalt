// src/models/qwen4exp/kernels/dec_moe.cu - the decode MoE tail and the persistent experts, on the shared expert kernels' device code.
#define IQ_DEV_ONLY
#include "../../../kernels/cuda/iq_kernels.cu"
#undef IQ_DEV_ONLY
#include "dec_moe.cuh"
#include "dec_moe_kernels.cuh"   // route, stage and wait
#include "dec_moe_host.cuh"   // the launchers
#include "dec_moe_tail.cuh"   // the FP8 tail kernels and the EXL3 / FP8 tail launchers
#include "pk_moe.cuh"   // persistent experts + combine, on the same device code
