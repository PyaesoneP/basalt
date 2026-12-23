# Flash-Next packs

## Flash-Next NVFP4 pack

The official file is NVIDIA's checkpoint ([nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4),
revision `fc694b54`) with dense projections as Q6_K. The converter reads the safetensors directly: experts move bit for bit, dense
tensors are quantized once from BF16.

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54 --local-dir nvidia

# 6-bit dense (the official file)
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"

# 8-bit dense variant
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia --dense-q8-0 \
    --out Qwen3.8-FN-NVIDIA-NVFP4-Q8.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

`--mtp-dense FILE` (the `mtp/dense` bytes of an official NVFP4, UD-IQ1_M, UD-IQ2_XS or UD-IQ3_XXS pack) swaps in a tuned drafter layer; the converter
records it in `meta.mtp.dense`. The base's vocabulary must be NVIDIA's.

## Flash-Next QAD pack

An alternative to the NVFP4 pack, from NVIDIA's quantization-aware distillation export
([nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD)): lower PPL, further from
BF16, no faster ([measured](../precision/qwen38-flash-next.md#qad-checkpoint)). The routed experts keep their NVFP4 codes and
scales; the MXFP8 projections and NVFP4 shared experts become Q6_K (Q8_0 where rows are not whole blocks), the indexer and
GDN a/b rows BF16, the FP8 n-gram shards Q8_0. The drafter and the vision tower come from a base pack.

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4-QAD --local-dir qad
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4.basalt --checkpoint qad \
    --out Qwen3.8-FN-NVFP4-QAD.basalt --name "Qwen3.8-Flash-Next NVFP4-QAD"
```

## Flash-Next FP4-Local pack

`--checkpoint` also reads Model Optimizer's FP4-Local layout, as in
[nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local): the shards sit in `tensors/`,
the routed experts' scales are CSF stream pairs (`weight_scale.nvfp4_csf_fixed`, `weight_scale.nvfp4_csf_exceptions`), the
projections are MXFP8, the norm weights F32 and the n-gram table NVFP4.

- **Experts:** each CSF pair decodes to the UE4M3 scales bit for bit; codes and scales then move as in the NVFP4 pack.
- **Projections:** MXFP8 values (E4M3 codes, one E8M0 scale per 32) widen to f32 exactly, then become Q6_K (Q8_0 where rows
  are not whole blocks), or BF16 where the engine reads BF16, as in the QAD pack.
- **N-gram table:** E2M1 code × UE4M3 block scale × `weight_scale_2`, stored as Q8_0 (one rounding).
- **Drafter and vision:** copied from the base pack.

```sh
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision b9ce18a6 --local-dir fp4-local
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4.basalt --checkpoint fp4-local \
    --out Qwen3.8-FN-FP4-Local.basalt --name "Qwen3.8-Flash-Next FP4-Local"
```

## Flash-Next EXL3 pack

From turboderp's EXL3 checkpoint (`quantization_config.quant_method` `exl3`, `mul1` codebook) alone: no base pack and no other
input.

```sh
python3 tools/convert/convert.py --checkpoint Qwen3.8-Flash-Next-exl3 --out Qwen3.8-FN-EXL3.basalt \
    --name "Qwen3.8-Flash-Next EXL3"
```

The conversion is lossless: every tensor is in the pack with the bits the checkpoint stores, and the engine reads each in its
stored format.

- **Linears:** every projection stays EXL3 in the `gguf` section, as its trellis (type 160 + 2K) with `<name>.exl3_suh` and
  `<name>.exl3_svh` beside it. A GDN projection's reordered axis moves in whole 16-value tiles. The indexer's fused
  projection is split into its q and k matrices on a 128-column boundary, which the output Hadamard leaves exact.
- **16-bit tensors:** BF16 and F16 as stored (`dense.index` kinds 4 and 5). The router, the hyper-connections, the shared
  expert gate and the GDN a and b rows are F16 in this checkpoint, and the kernels read them as F16. The 1-D vectors are
  widened to F32 at load, which is exact.
- **Experts:** each expert's region of the checkpoint, byte for byte, in the `experts.exl3` section. `experts.layout` v8 gives
  each layer's blob (gate, up and down, each role's suh, svh, mul1 and trellis); `experts.idx` (v2) gives each expert's region
  offset in `experts.exl3`.
- **N-gram table:** the checkpoint's `ngram_embedding.safetensors`, whole, in the `ngram` section; `ngram.idx` (v2) gives its
  rows', bias's and head offsets in that section.
- **Token embedding:** BF16, as the checkpoint stores it.
- **Drafter:** the checkpoint's own MTP layer in `mtp/dense`, `mtp/dense.index` and `mtp/experts`. Its projections and experts
  are EXL3 blobs, its 16-bit tensors are as stored, and its norms are widened to F32 with exllamav3's +1. With no
  `mtp/draft_vocab`, it drafts over the whole EXL3 output head.
- **Vision tower:** `vision/mmproj` holds the checkpoint's `model.visual.*` tensors: the projections are EXL3, and the biases,
  norms and patch embedding are F16. The fused BF16 `attn.qkv` copy, which exllamav3 does not run, is left out. The engine's
  encoder (`--vision dynamic`) reconstructs the EXL3 matrices as FP16 at load and runs its products in FP16. The MLP's
  padding rows (4304 to 4352, with svh and bias 0) contribute exactly zero, so the encoder drops them after checking that they
  are zero. The vision sidecar (`--vision cpu` or a GPU number) has no EXL3 kernels and refuses this projector.
- **hc8:** the int8 copies of the hyper-connection matrices, quantized from the stored F16 values.

The pack holds everything it runs from, so the checkpoint can be deleted once it is made. A start whose experts fit in RAM
copies them into the resident expert arena, as other packs do. Otherwise, and with `--mmap-experts`, each expert is read from
the `experts.exl3` section as it is used: a blob is assembled from its three ranges. With an expert profile, the RAM takes the hottest experts
that fit beside the GPU cache.
With the application cache (`--direct-cache-gib`), that RAM copy then follows the conversation: before each request, the experts
the last requests routed most and the cache holds whole replace the copy's coldest ones, at most 1 GiB of copies per request and
no SSD read. Which experts a conversation routes differs from the profile and stays steady within it, so this cut the SSD reads
of a 12-turn agent conversation by 12% and sped its decode up 10%. Experts move only between RAM places, so output is unchanged.

The pack drafts with its MTP drafter. With no `mtp/draft_vocab` (a pack made from the checkpoint alone has none) the drafter
reads the whole EXL3 output head, which is already in VRAM. A pack with a draft vocabulary cuts the draft head from the output
head's rows instead: at load the engine decodes those rows in blocks of 4,096 and requantizes them to Q8_0 (275.7 MiB over
106,299 tokens, built in about 10 s). The main model scores every drafted token, so the drafter moves only the acceptance rate.
The experts run in verify windows, and a wider window rounds them differently from the plain decode: an 8-row window differed
from it in tests, so `--spec 1` (one row per step) is the plain decode.
The expert placement (the RAM copy's size and the adaptive tier) also changes the rounding, so
pin it for repeatable output: `--resident-budget-gib N --adapt-swaps 0 --peer-adapt-swaps 0`.
