# Qwen3.8-Flash-Next precision

Where Flash-Next rounds and what it costs. Qwen4 A3B runs the same code. Guide: [Flash-Next](../models/qwen38-flash-next.md).
Method: [how quality is measured](quality.md).

## Scores

[Wikitext KLD](quality.md#wikitext-kld) of the EXL3 4.18-bit pack against the BF16 model, `--kv int8`, windows of three tokens:

| Chunks | Engine | PPL (BF16: 3.2733) | KLD | Same first choice |
| --- | --- | --- | --- | --- |
| 100 | the older one | 3.2997 | 0.0437 | 93.27% |
| 10 | the older one | | 0.0648 | 94.4% |
| 10 | `basalt-next` | | 0.0653 | 95.2% |

The first ten chunks score higher than the hundred. The two engines agree on them within the noise of so few.

## Where each part rounds

| Part | EXL3 pack | NVFP4 and GGUF packs | Arithmetic |
| --- | --- | --- | --- |
| Experts | EXL3 codes as stored | NVFP4 codes and scales, or GGUF blocks, as stored | 8-bit activations, on the card and on the CPU |
| Projections of attention and DeltaNet | EXL3 | Q6_K or Q8_0 | 8-bit activations |
| Router, DeltaNet gates, n-gram projections | F16 | BF16 | fp32 |
| Hyper-connections | an 8-bit copy with an fp16 scale for 32 values | the same | fp32 sums |
| Output head | EXL3 | Q8_0, or Q6_K | see [the head](#the-output-head) |
| Attention rows | as `--kv` says | the same | fp32 scores |
| Running state | fp32 | fp32 | fp32 |
| Drafter | EXL3 | Q8_0 dense, Q2_0 experts | proposes only |

**Prompts** are computed in another way than windows: 16-bit products over a whole chunk, or the FP4 tensor cores for NVFP4 experts. On
2,049-token prompts of an NVFP4 pack the FP4 path costs 0.0018 KLD (0.0002 to 0.0035) against 8-bit activations.

**The CPU** rounds about 1% of a layer's routed output differently from the card. With 98.8% of the rows on the CPU the KLD moved by
-0.0005 (-0.0015 to +0.0005), which is nothing measurable, but single tokens can change ([what changes a
reply](index.md#what-changes-a-reply)).

## Attention caches

What a form of `--kv` costs, paired against `int8` for the smaller ones and against `fp16` for `int8`, 100 chunks:

| Switch | Paired dKLD [95% CI] | Top-1 points | Verdict |
|---|---|---|---|
| int8 KV against fp16 KV | +0.0000 [-0.0010, +0.0010] | +0.15 | lossless |
| k8v4 KV | +0.0056 [+0.0038, +0.0073] | -0.20 | measurable |
| q4_0 KV | +0.0093 [+0.0074, +0.0112] | -0.38 | measurable |

`int8` is as good as `fp16` and takes half the memory. `nvfp4` has not been scored on its own.

## Measured costs

These and the tables above for caches, prompts and the CPU were measured by upstream on its NVFP4 pack, with an RTX 5090 (400 W) and an RTX 5060 Ti
(180 W) holding experts beside it: 100 chunks, the experts pinned, the mean over chunks with a 95% interval. They say what a
rounding costs, which does not depend on the machine. A row shows what taking its rounding away does to the KLD, so a negative number is
its cost. **Lossless** means the interval contains 0.

| Switch | Paired dKLD [95% CI] | Top-1 points | Verdict |
|---|---|---|---|
| Q6_K dense projections, against BF16 dense | -0.0072 [-0.0086, -0.0058] | +0.82 | measurable |
| Q6_K dense, against Q8_0 dense | -0.0059 [-0.0074, -0.0043] | +0.55 | measurable |
| Q8_0 dense, against BF16 dense | -0.0014 [-0.0025, -0.0003] | +0.27 | measurable |
| int8 hc copy (`hc8`) in decode | -0.0002 [-0.0014, +0.0011] | +0.02 | lossless |
| int8 activations into GDN and QSA projections | -0.0004 [-0.0014, +0.0006] | -0.04 | lossless |
| int8 activations into the shared expert | +0.0005 [-0.0004, +0.0014] | -0.02 | lossless |
| int8 activations into the head | -0.00009 [-0.00012, -0.00005] | 0.00 | measurable, 0.1% of KLD |
| int8 activations into routed experts (W4A8) | +0.0002 [-0.0008, +0.0012] | -0.15 | lossless |
| fast math and approximate intrinsics | -0.0003 [-0.0012, +0.0006] | +0.11 | lossless |
| verify window width, T 1 against T 3 | 0 | 0 | lossless, 5,100 of 5,100 rows bitwise equal |

With every rounding off at once the KLD falls from 0.0621 to 0.0531.

## Drafting

Verification decides every token, so the drafter's own rounding moves the share of drafts accepted and never the text. A biased
request, a grammar or a stop applies to each verified row. On an EXL3 pack the draft head is the output head itself.

## The output head

Reading all 248,320 rows of the head for each row of a window is slow, so the GGUF heads are scored in two stages:

- **Q8_0, exact.** A first pass over the upper bits bounds every logit. Rows whose bound reaches the K-th best are then scored in full, where K
  covers what the sampler can choose. The result is the exact head's.
- **Q6_K, approximate tail.** A 2-bit copy scores every row, and those within 4 of the 64th best are scored in full. The tail keeps the
  copy's error: KLD +0.0022, no change of the first choice in 25,500 rows.

An EXL3 head is computed whole.

## Video

A video reaches the encoder as transformers' Qwen3VLVideoProcessor prepares it. On four clips the sampled frames, canvas, groups and
timestamps are identical. The pixel values after normalisation are within one uint8 step: 0.016% and 0.007% of values are one step
off on 320x240 and 640x360 sources, 0.1% on a 720x358 one (40 of 14.9 M two steps). Frames convert to RGB with their own colour matrix, as PyAV's do.
What differs is the resize: the image path's Pillow-style bicubic against torchvision's float antialiased bicubic.

A group's two frames go through the patch embedding's two temporal taps apart (W0 a + W1 b, rel L2 6e-7 to 9e-7 against double
precision). A picture keeps the summed taps. In the prompt, the template's whole video marker
becomes per-group `<t seconds>` text and pads, as the processor at the model's release (transformers 4.57.1) writes it.

## Relaxed drafting

`--relaxed-drafting P` keeps a draft in a sampled reply when its row gave it at least the probability P, even where the row's own
draw was another token. At that row the reply takes the likelier token instead of drawing. Greedy replies, biases, JSON, tool names
and slots stay exact.

Measured by upstream on a GGUF pack at temperature 1 (RTX 5090 at 400 W, RTX 5060 Ti at 180 W):

| P | Tokens a window | Decode | Mean distance from the model's distribution |
| --- | --- | --- | --- |
| off | | 332.5 tok/s | 0 |
| 0.5 | +7% | 366.9 tok/s | 0.043 |
| 0.3 | +12% | 385.5 tok/s | 0.073 |
| 0.2 | +15% | 399.1 tok/s | 0.089 |

Accuracy on gsm8k and MMLU-Pro did not fall. What it costs is variety, which those tasks do not measure, and which the KLD gate cannot
see because it scores logits and not draws.

## Lossy routing options

What they do: [quality](quality.md#lossy-routing-flags). `--route-prior` and `--route-tail-skip` together, measured by upstream (100 chunks, 400
W and 180 W):

| Pack | Prior / kept | KLD | Same first choice | Decode |
| --- | --- | --- | --- | --- |
| NVFP4 | off | 0.0614 | 91.81% | 281.6 tok/s |
| NVFP4 | 1.5 / 7 | 0.2240 | 85.00% | 289.0 tok/s |
| NVFP4 | 16 / 1 | 0.4800 | 78.72% | 329.0 tok/s |

The gain and the error both grow with the share of experts outside VRAM. The bare defaults are not measured.
