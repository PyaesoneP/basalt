# `.basalt` file format changelog

The version is the `u32` after the magic in the file's header. The engine reads one version; the
[model file](model-file.md) page describes the current one.

## Version 2

The current version. The engine refuses version 1 files.

- **Contains:** `meta`, `tokenizer/*`, `dense`, `dense.index`, `experts`, `experts.layout`, `gguf`, `mtp/*`, `hc8`,
  `dspark/gguf`, `vision/*`.
- **Added `hc8`, now required:** the int8 copies of the hyper-connection matrices the decode reads, so a
  start reads them as they are and skips reading and quantizing the BF16 matrices.
- **Removed `profile`:** the expert profile decides which experts start in VRAM. It is placement policy that improves
  independently of the weights, so it moved to the engine (`data/profiles`), where a better profile needs no new file.
- **`experts.layout` v7, no version change:** a layer whose gate and up rows differ in type (Unsloth's UD-IQ1_S: IQ2_S gate
  and IQ2_XXS up on one layer) gives the up type as a sixth column under an `# experts v7` header. The converter writes v7
  only for such a model; every other pack keeps v5 (GGUF) or v6 (NVFP4). An engine from before v7 refuses a v7 pack and asks
  for an update.
- **Tensor type 45, `NVFP4_PLANES`, no version change:** NVFP4 as a code plane and 128 x 4-tiled UE4M3 scales (the TMA
  layout), the FP32 scale a separate `<name>.scale`. The Qwen3.8-27B
  pack's MLP and head use it; the engine refuses that pack's older ggml-block form.
- **Tensor type 44, `F8_E4M3`, no version change:** one E4M3 code per value with the matrix's FP32 scale as a separate
  `<name>.scale` tensor (F32 [1]), as NVIDIA's FP8 checkpoints store them. The Qwen3.8-27B pack's projections use it. An engine
  from before it refuses such a tensor by name ("the dense kernels read ...").
- **Engram row types, no version change:** the `engram` section holds rows of IQ4_NL, Q5_K, Q6_K, MXFP4 or MXFP8
  (type 43: one E8M0 scale, then 32 E4M3 codes per 32 values, as Unsloth's standalone table stores it), with the
  geometry in `meta.engram` (`type_id`, `row_values`, `row_bytes`). An engine from before the wider set refuses an
  unknown `type_id`.
- **Added `dspark/gguf`, optional, no version change:** a DeepSeek pack's DSpark drafter. The engine ignores sections it
  does not name, so an engine from before it runs such a pack plain, and a pack without it runs plain on any engine.
- **Trimmed `meta`:** no `sampling` (the server reads the GGUF metadata's `general.sampling.*` keys), no `profile` or
  `hc8` records and no converter revision, provenance that changed whenever a section was replaced.
- **Lossless EXL3 packs, no version change:** `dense.index` kind 5 is an F16 tensor kept as stored, beside kind 4 (BF16).
  `mtp/dense.index` v2 (`# basalt mtp dense v2`) names each row's form: `exl3_<type>` device blobs, `f16`, `bf16`, `f32`
  or `q8_0`. Its last row, `experts exl3_<type> n_ff n_embd 0 blob`, gives the per-expert blob of `mtp/experts`. An EXL3
  pack's `vision/mmproj` holds EXL3 matrices (types 160 + 2K) with `<stem>.exl3_suh` and `<stem>.exl3_svh` (F16) beside
  them, and F16 biases, norms and patch embedding. The indexer's q and k projections in `gguf` may be EXL3. Such a pack needs an
  engine with these changes: an older one reads its F16 tensors, drafter and projector in other forms.
- **EXL3 packs are self-contained, no version change:** `experts.exl3` holds the expert regions and `ngram` the n-gram
  table, copied from the checkpoint. `experts.idx` v2 (`l e offset` in `experts.exl3`) and `ngram.idx` v2 (`section ngram`)
  give offsets in those sections and name no file. The engine reads only v2; an EXL3 pack from before must be converted again.
- **EXL3 sections and tensor types, no version change:** `experts.idx` (an EXL3 pack's expert regions, and the checkpoint
  shards they are in) and `ngram.idx` (the n-gram table's place in its file) are optional sections. `experts.layout` v8
  gives an EXL3 layer's blob (nine part offsets and six role ranges under `# experts v8`). Tensor types 162 to 176 are EXL3
  matrices, 160 + 2K. An engine from before v8 refuses a v8 layout, and one built without `BASALT_EXL3` refuses the types.

## Version 1

- **Contains:** `meta` (with `sampling`, `profile` and `hc8` records and the converter's git revision),
  `tokenizer/*`, `dense`, `dense.index`, `experts`, `experts.layout`, `gguf`, `mtp/*`, `profile`, optionally `hc8`,
  `vision/*`.
- The first single-file format: everything the engine, the server and the vision sidecar load. Without `hc8` the
  engine quantized the hyper-connection matrices at every start.
