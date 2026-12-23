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

From turboderp's EXL3 checkpoint (`quantization_config.quant_method` `exl3`, `mul1` codebook), with a base pack for the vision
tower and the tokenizer:

```sh
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4.basalt --checkpoint Qwen3.8-Flash-Next-exl3 \
    --out Qwen3.8-FN-EXL3.basalt --compat-bf16 --name "Qwen3.8-Flash-Next EXL3"
```

- **Linears:** every projection stays EXL3 in the `gguf` section, as its trellis (type 160 + 2K) with `<name>.exl3_suh` and
  `<name>.exl3_svh` beside it. A GDN projection's reordered axis moves in whole 16-value tiles.
- **Experts:** each expert's region of the checkpoint, byte for byte, in the `experts.exl3` section. `experts.layout` v8 gives
  each layer's blob (gate, up and down, each role's suh, svh, mul1 and trellis); `experts.idx` (v2) gives each expert's region
  offset in `experts.exl3`.
- **N-gram table:** the checkpoint's `ngram_embedding.safetensors`, whole, in the `ngram` section; `ngram.idx` (v2) gives its
  rows', bias's and head offsets in that section.
- **Token embedding:** BF16, as the checkpoint stores it.
- **Rounding:** `--compat-bf16` is required. The indexer's fused projection is decoded to BF16, and an F16 tensor the engine reads
  as BF16 (the router, the hyper-connections, the GDN a and b rows) is rounded to nearest-even. `meta.conversions` records each one.

The pack holds everything it runs from, so the checkpoint can be deleted once it is made. A start whose experts fit in RAM
copies them into the resident expert arena, as other packs do. Otherwise, and with `--mmap-experts`, each expert is read from
the `experts.exl3` section as it is used: a blob is assembled from its three ranges. With an expert profile, the RAM takes the hottest experts
that fit beside the GPU cache.
With the application cache (`--direct-cache-gib`), that RAM copy then follows the conversation: before each request, the experts
the last requests routed most and the cache holds whole replace the copy's coldest ones, at most 1 GiB of copies per request and
no SSD read. Which experts a conversation routes differs from the profile and stays steady within it, so this cut the SSD reads
of a 12-turn agent conversation by 12% and sped its decode up 10%. Experts move only between RAM places, so output is unchanged.

The pack drafts with its MTP drafter. The draft head is cut from the output head's rows, which an EXL3 head stores as a trellis, so
at load the engine decodes the draft vocabulary's rows in blocks of 4,096 and requantizes them to Q8_0 (275.7 MiB over 106,299
tokens, built in about 10 s). The experts run in verify windows, and a wider window rounds them differently from the plain decode:
an 8-row window differed from it in tests, so `--spec 1` (one row per step) is the plain decode.
The expert placement (the RAM copy's size and the adaptive tier) also changes the rounding, so
pin it for repeatable output: `--resident-budget-gib N --adapt-swaps 0 --peer-adapt-swaps 0`.
