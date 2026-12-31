# `.basalt` file format changes

The version is the `u32` after the magic in the file's header. The engine reads version 2. The format itself: [model
file](model-file.md).

## Version 2

- **Sections:** `meta`, `tokenizer/*`, `dense`, `dense.index`, `experts`, `experts.layout`, `gguf`, `mtp/*`, `hc8`, `vision/*`. The engine
  ignores a section it does not know.
- **`hc8` is new and required** for the Qwen4 family: the 8-bit copies of the hyper-connection matrices, so a start does not have to
  make them.
- **`profile` is gone:** which experts start in VRAM is not a property of the weights. Profiles are in `data/profiles`.
- **`meta` is smaller:** the default sampling is read from the GGUF metadata's `general.sampling.*` keys.

Added since, without a new version. An engine from before one of these refuses a pack that uses it:

- **`experts.layout` v7:** a layer whose gate and up rows have different types has a sixth column (`# experts v7`). Other packs keep v5 (GGUF) or
  v6 (NVFP4).
- **`experts.layout` v8:** an EXL3 layer's blob, nine part offsets and six role ranges (`# experts v8`).
- **EXL3 tensor types** 162 to 176 (160 + 2K), each matrix with `<name>.exl3_suh` and `<name>.exl3_svh` beside it.
- **`experts.exl3` and `ngram`:** the expert regions and the n-gram table of an EXL3 checkpoint, inside the pack. `experts.idx` v2 and
  `ngram.idx` v2 give the offsets in them. EXL3 packs with v1 of these have to be converted again.
- **`dense.index` kinds 4 and 5:** a BF16 and an F16 tensor kept as stored.
- **`mtp/dense.index` v2:** the form of each of the drafter's tensors (`exl3_<type>`, `f16`, `bf16`, `f32`, `q8_0`), and the blob size of its
  experts.
- **Type 44, `F8_E4M3`:** one code a value, with the matrix's FP32 scale as `<name>.scale`.

## Version 1

The first single file. It held the profile and the default sampling, and no `hc8` section.
