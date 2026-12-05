"""qwen4moe: Qwen4-35B-A3B (the FP8 release, `Qwen4MoeForConditionalGeneration`). The layers follow the Flash-Next
family (hybrid gated DeltaNet and sparse attention, hyper-connections, the PLE n-gram table), with the same float forms
as qwen4exp; its routed experts are FP8 with block scales and its n-gram table is read in place from the checkpoint."""
from __future__ import annotations

from . import Arch, register

# The engine's stored form of each dense tensor. The checkpoint stores every non-expert float tensor as BF16, so every
# one is BF16 here: nothing is widened to F32 or F16 in the pack (the engine widens the 1-D vectors it reads as F32 on
# the device at load, exactly). The projections and the head/embedding are BF16 as the checkpoint has them.
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "BF16",
    "attn_q_norm.weight": "BF16", "attn_k_norm.weight": "BF16", "hc_attn_norm.weight": "BF16",
    "hc_ffn_norm.weight": "BF16", "output_hc_norm.weight": "BF16", "indexer.q_norm.weight": "BF16",
    "indexer.k_norm.weight": "BF16", "ple_norm_conv.weight": "BF16", "ple_norm_key.weight": "BF16",
    "ple_norm_query.weight": "BF16", "ssm_a": "BF16", "ssm_conv1d.weight": "BF16", "ssm_dt.bias": "BF16",
    "ssm_norm.weight": "BF16",
}


class Qwen4Moe(Arch):
    name = "qwen4moe"
    form_table = FORM
    # the PLE table is not in the dense pool; the n-gram index names its FP8 shards instead
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None

    def default_name(self, first_gguf, kv, sections_from=False):
        return "Qwen4-35B-A3B"


register(Qwen4Moe())
