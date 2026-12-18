# Models

A model is one `.basalt` file. The server reads the architecture from the file and picks the chat format, tool syntax and thinking
switch. Several models can share one address ([router](../configuration/models.md)). The two Qwen4 models below share the engine
code, chat format and flags, at two widths. Mistral 5 Nano (`mistral5`) runs on its own code in `src/models/mistral5`, on the
fork's expert tiers and layer-major prompt reads: [its page](mistral5.md).

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4moe` |
| Packs | turboderp's EXL3 (this fork's served pack, its experts read in place from the checkpoint), NVIDIA's NVFP4 experts, or Unsloth's GGUF types ([model file](../model-file.md#flash-next-packs)) | Qwen's FP8 checkpoint as stored: FP8 block-128 experts, BF16 dense weights and head, the FP8 n-gram table; 8-bit copies of the hyper-connections only ([model file](../model-file.md#qwen4-35b-a3b-pack)) |
| Experts | 512 per layer, top-10 | 256 per layer, top-8 |
| Context | default 8,192; `--max-context` sets it, up to 262,144, past it with `--rope-scaling yarn` | as Flash-Next |
| Drafting | MTP drafter in the pack, on; `--spec` default 8. The EXL3 pack's draft head is decoded from its EXL3 output head | the MTP drafter when the pack carries one (the converter writes none; [model file](../model-file.md#qwen4-35b-a3b-pack)); `--spec` default 8 |
| Chat, tools, thinking | yes; `<tool_call>` tools | as Flash-Next |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | as Flash-Next |
| Images | `--vision dynamic`, a GPU number or `cpu` | the pack's vision tower, as Flash-Next |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | as Flash-Next, not measured |
| `--kv` | fp16 (default), int8, q4_0, k8v4 | as Flash-Next |
| `gpu-mode peer` | up to 4 cards: experts and prompt layers | as Flash-Next |
| `gpu-mode split` | up to 8 cards | as Flash-Next |
| Parallel slots | yes; each slot drafts | yes |
| SSD experts | the application cache (`--direct-cache-gib`), the RAM copy's re-rank, layer-major prompt reads | as Flash-Next |
| Read-ahead (`--read-ahead gpu`) | yes, with the application cache | no: the approximate pass needs Flash-Next's widths (off, with a warning) |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip`, `--route-skip-uncached` (off) | as Flash-Next |
| `basalt-bench --quality` | yes | yes |
| Guide | [guide](qwen38-flash-next.md) | this page |
| Precision | [precision](../precision/qwen38-flash-next.md) | not measured against BF16 yet |
