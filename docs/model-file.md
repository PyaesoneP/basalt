# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template, MTP
drafter, 8-bit hyper-connection copies, vision projector, and the GGUF metadata with default sampling. Flags and the expert profile are
not in it.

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
stay where it is. Only the hyper-connections get 8-bit copies (`hc8`). The pack has no drafter.
