# Models

A model is one `.basalt` file. The server reads the architecture from the file and picks the chat format, tool syntax and thinking
switch. Several models can share one address ([router](../configuration/models.md)). Both models are the Qwen4 mixture-of-experts
family: the same engine code, chat format and flags, at two widths.

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4moe` |
| Packs | NVIDIA's NVFP4 experts, turboderp's EXL3, or Unsloth's GGUF types ([model file](../model-file.md#flash-next-packs)) | Qwen's FP8 checkpoint as stored: FP8 block-128 experts, BF16 dense weights and head, the FP8 n-gram table; 8-bit copies of the hyper-connections only ([model file](../model-file.md#qwen4-35b-a3b-pack)) |
| Experts | 512 per layer, top-10 | 256 per layer, top-8 |
| Context | default 8,192; `--max-context` sets it, up to 262,144, past it with `--rope-scaling yarn` | as Flash-Next |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | none: the pack has no drafter |
| Chat, tools, thinking | yes; `<tool_call>` tools | as Flash-Next |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | as Flash-Next |
| Images | `--vision dynamic`, a GPU number or `cpu` | the pack's vision tower, as Flash-Next |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | not measured |
| `--kv` | fp16 (default), int8, q4_0, k8v4 | as Flash-Next |
| `gpu-mode peer` | up to 4 cards: experts and prompt layers | as Flash-Next |
| `gpu-mode split` | up to 8 cards | as Flash-Next |
| Parallel slots | yes; each slot drafts | yes |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off) | `--route-prior`, `--route-tail-skip` (off) |
| `basalt-bench --quality` | yes | yes |
| Guide | [guide](qwen38-flash-next.md) | this page |
| Precision | [precision](../precision/qwen38-flash-next.md) | not measured against BF16 yet |
