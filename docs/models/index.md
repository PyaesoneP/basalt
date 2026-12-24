# Models

A model is one `.basalt` file. The server reads the architecture from the file and picks the chat format, tool syntax
and thinking switch. Several models can share one address ([router](../configuration/models.md)). The two Qwen4 models
share the engine code, chat format and flags, at two widths. Mistral 5 Nano runs on its own code in
`src/models/mistral5`, over the shared expert tiers and serving loop.

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| --- | --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4moe` | `mistral5` |
| Packs | turboderp's EXL3 (this fork's served pack, every tensor as the checkpoint stores it), NVIDIA's NVFP4 experts, or Unsloth's GGUF types ([model file](../model-file.md#flash-next-packs)) | Qwen's FP8 checkpoint as stored: FP8 block-128 experts, BF16 dense weights and head, the FP8 n-gram table; 8-bit copies of the hyper-connections only ([model file](../model-file.md#qwen4-35b-a3b-pack)) | built from Mistral's release: MXFP4 experts as stored, BF16 mixers, head and vision tower ([model file](../model-file.md#mistral-5-pack)) |
| Experts | 512 per layer, top-10 | 256 per layer, top-8 | 512 per layer, top-10 |
| Context | default 8,192; `--max-context` sets it, up to 262,144, past it with `--rope-scaling yarn` | as Flash-Next | default 8,192; `--max-context` from 1,024 up to 1,048,576 |
| Drafting | MTP drafter in the pack, on; `--spec` default 8. The EXL3 pack drafts over its EXL3 output head | the MTP drafter when the pack carries one (the converter writes none; [model file](../model-file.md#qwen4-35b-a3b-pack)); `--spec` default 8 | the MTP block in the pack, off; `--spec` 2 to 4 |
| Chat, tools, thinking | yes; `<tool_call>` tools | as Flash-Next | yes; `[TOOL_CALLS]` tools |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | as Flash-Next | `low`, `high`, `max` (`none` = `low`, `medium` = `high`); a number is refused |
| Images | `--vision dynamic`, a GPU number or `cpu` | the pack's vision tower, as Flash-Next | `--vision dynamic` only |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | as Flash-Next, not measured | no |
| `--kv` | fp16 (default), int8, q4_0, k8v4 | as Flash-Next | fp8 (default), int8 |
| `gpu-mode peer` | up to 4 cards: experts and prompt layers | as Flash-Next | no |
| `gpu-mode split` | up to 8 cards | as Flash-Next | no |
| Parallel slots | yes; each slot drafts | yes | no |
| SSD experts | the application cache (`--direct-cache-gib`), the RAM copy's re-rank, layer-major prompt reads | as Flash-Next | the page cache, layer-major prompt reads (on by default); the application cache and the RAM copy run, slower ([measured](mistral5.md#experts)) |
| Read-ahead (`--read-ahead gpu`) | yes, with the application cache | no: the approximate pass needs Flash-Next's widths (off, with a warning) | no |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip`, `--route-skip-uncached` (off) | as Flash-Next | none |
| `basalt-bench --quality` | yes | yes | not run yet |
| Guide | [guide](qwen38-flash-next.md) | this page | [guide](mistral5.md) |
| Precision | [precision](../precision/qwen38-flash-next.md) | not measured against BF16 yet | not measured against a BF16 reference yet |
