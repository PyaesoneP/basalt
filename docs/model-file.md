# The `.basalt` model file

One file holds everything a model needs to run: weights, tokenizer and chat template, drafter, vision tower and default sampling.
Settings and the expert profile are not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2, up to 511 named sections, each with offset, size and SHA-256), then the
  sections, aligned to 2 MiB. [model_format.hpp](../include/basalt/core/model_format.hpp) is the definition.
- **Versions:** the engine reads version 2. What each form added: [file format changes](basalt-file-changelog.md).

## Build a pack

`tools/convert/convert.py` reads a checkpoint and writes a pack. `--help` describes every input.

| Model | From | Command |
| --- | --- | --- |
| Flash-Next, EXL3 | turboderp's EXL3 checkpoint | `convert.py --checkpoint DIR --out PACK` ([details](model-file/qwen38-flash-next.md#flash-next-exl3-pack)) |
| Flash-Next, NVFP4 | NVIDIA's checkpoint and a base pack | [details](model-file/qwen38-flash-next.md#flash-next-nvfp4-pack) |
| Flash-Next, GGUF types | Unsloth's GGUF | [below](#from-a-gguf) |
| Qwen4 A3B, FP8 | Qwen's FP8 checkpoint | `convert.py --checkpoint DIR --out PACK` (format conversion only; not runnable by `basalt-next`) |
| Mistral 5 Nano | Mistral's release | `convert.py --checkpoint DIR --out PACK` ([below](#mistral-5-pack)) |

The NVFP4 pack of Qwen4 A3B comes from upstream's converter ([Qwen4 A3B](models/qwen4-35b-a3b.md#pack)).

## Qwen4-35B-A3B pack

The FP8 checkpoint as stored: the experts keep their FP8 codes and FP32 block-128 scales, every other weight stays BF16, and only the
hyper-connections get 8-bit copies (`hc8`). The n-gram table is read in place from the checkpoint's shards, so the checkpoint has to stay where it
is. The converter writes no drafter. Another A3B pack can lend its own: `append_section` in `tools/model_file.py` adds its four
`mtp/` sections behind the file's end, and `undo_append` takes them off again.

The pack names itself `qwen4moe`. Full FP8 pack loading is a known unsupported gap in `basalt-next`: the FP8 kernels and format tests
are present, but there is no complete runtime model entry or pack loader for this format. Use the NVFP4 `qwen4exp` pack for Qwen4 A3B
with `basalt-next`.

## Mistral 5 pack

`python3 tools/convert/convert.py --checkpoint MISTRAL_DIR --out MODEL.basalt` builds the whole pack from Mistral's
release: a directory with `params.json`, `tekken.json` and `consolidated-*.safetensors`
(`tools/convert/checkpoint_mistral5.py`). It needs nothing from the checkpoint afterwards.

| Section | Holds |
| --- | --- |
| `experts`, `experts.layout` | the routed experts of the 28 layers and of the MTP block, MXFP4 with the release's codes and scales |
| `gguf` | every other tensor, the MTP block's and the vision tower's included |
| `tokenizer/*`, `meta` | from `tekken.json` and `params.json` |

In `gguf`, the projections the release stores with block-32 power-of-two scales (sparse attention, shared experts, dense MLPs) are
MXFP8 with those scales, rounded once from BF16. The mixers, routers, output head, embedding and vision tower stay BF16, and norms
and other vectors are F32. There is no `hc8`, `mtp/*` or `vision/mmproj` section.

## From a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--compat-bf16` converts projections the GGUF stores as BF16.
