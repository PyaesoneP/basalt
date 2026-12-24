# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template,
MTP drafter, 8-bit hyper-connection copies (Qwen4 packs), vision projector, and the GGUF metadata with default
sampling. Flags and the expert profile are not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB. Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** the engine reads version 2 only. What changed: [file format changes](basalt-file-changelog.md).

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

Each pack's sections, inputs and converter command are on the page for its model.

## Flash-Next packs

NVFP4, QAD, FP4-Local and EXL3: [Flash-Next packs](model-file/qwen38-flash-next.md).

## Qwen4-35B-A3B pack

`python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.basalt` builds the whole pack from Qwen's FP8 checkpoint
(`tools/convert/checkpoint_qwen4moe.py`). The routed experts keep the checkpoint's FP8 codes and FP32 block-128 scales, every
other float tensor stays BF16, and the PLE n-gram table is read in place from the checkpoint's FP8 shards, so the checkpoint must
stay where it is. Only the hyper-connections get 8-bit copies (`hc8`).

The converter writes no drafter (the checkpoint's `mtp.*` tensors are left out). A pack that has one, such as an A3B pack built
with the drafter, can lend its four sections (`mtp/dense`, `mtp/dense.index`, `mtp/experts`, `mtp/draft_vocab`): `append_section` in
`tools/model_file.py` adds a section past the file's end without moving any other, then rewrites the header in one write, and
`undo_append` restores the file bit for bit from the undo folder it kept. `meta.mtp.copied_from` names the source pack and each
section's hash. The engine then drafts with it at A3B's widths: the draft layer's experts are Q2_0, and the draft rows of the BF16
output head are requantized to Q8_0 at load, which moves the acceptance rate and never the text.

## Mistral 5 pack

`python3 tools/convert/convert.py --checkpoint MISTRAL_DIR --out MODEL.basalt` builds the whole pack from Mistral's
release: a directory with `params.json`, `tekken.json` and `consolidated-*.safetensors`
(`tools/convert/checkpoint_mistral5.py`). It needs nothing from the checkpoint afterwards.

| Section | Holds |
| --- | --- |
| `experts`, `experts.layout` | the routed experts of the 28 layers and of the MTP block, MXFP4 with the release's codes and scales |
| `gguf` | every other tensor, the MTP block's and the vision tower's included |
| `tokenizer/*`, `meta` | from `tekken.json` and `params.json` |

In `gguf`, the projections the release stores with block-32 power-of-two scales (sparse attention, shared experts,
dense MLPs) are MXFP8 with those scales, rounded once from BF16. The mixers, routers, output head, embedding and
vision tower stay BF16; norms and other vectors are F32. There is no `hc8`, `mtp/*` or `vision/mmproj` section.
