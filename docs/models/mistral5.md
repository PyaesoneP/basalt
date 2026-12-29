# Mistral 5 Nano

Mistral's preview release
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)),
architecture id `mistral5`. It runs with the same command as any model: `basalt serve PACK`. Build it with
`-DBASALT_MODELS=all` or `"qwen4exp;mistral5"` ([building](../building.md)). The converter makes the pack from the
release alone ([model file](../model-file.md#mistral-5-pack)).

## The model

- 44 blocks: 32 DeltaProduct mixers, 8 sparse (DSA) multi-query attention layers and 4 dense MLPs; 28 mixture-of-experts layers
  with 512 experts each (top-10) and an MTP block with its own experts layer.
- The experts are MXFP4 as released (46.2 GiB). The DeltaProduct mixers and the head stay BF16, and nothing is rounded beyond
  what the release stores. Decode activations into the experts are MXFP8, as in the reference.
- The vision tower (Pixtral, 30 layers of width 2048) and its adapter are BF16 tensors in the pack.

## Settings

| Flag | |
| --- | --- |
| `--kv` | `fp8` (default) or `int8`: the sparse attention's KV rows |
| `--max-context` | 1,024 up to the pack's context length; 131,072 runs on a 12 GB card |
| `--kv-resident N` | the attention rows of the first N positions on the card, the others in page-locked RAM (default 0: all on the card) |
| `--spec N` | 2 or more: windows of N rows, the MTP block drafting up to N - 1 tokens (at most 3); off by default |
| `--expert-cache N` | the VRAM tier's expert slots (default: what the card has left) |
| `--expert-profile`, `--expert-profile-save` | the tier's routing profile: read at start, learned and saved at exit |
| `--prefill-layer-major N` | the most prompt rows that share one copy of a layer's experts (default 32,768; 65,536 pins up to 3 GiB of rows during a read) |
| `--prefill-chunk N` | the prompt chunk's rows (default 512) |
| `--vision` | the in-engine image encoder (the server's `vision: dynamic`) |

Reasoning effort is `low`, `high` or `max`, in the release's instruct format (`none` runs as `low`, `medium` as
`high`); tools use `[TOOL_CALLS]NAME[ARGS]{...}`. Prompts render as the release's v15 instruct tokenizer writes them:
consecutive user or assistant messages join into one turn, a JSON response format's schema goes into the model
settings, and control-token text inside a message stays text. In a reply too, only the control tokens themselves open a call
or end the thinking: the same text in ordinary tokens, such as a quoted example of a call, is part of the answer. Pictures go in user turns and tool results; one in an
assistant turn is refused, as the release refuses it.

### Long contexts

A position takes 6.3 KiB of caches on the card with `--spec` (5.2 KiB without), and what they leave goes to the VRAM expert
tier, which needs 512 slots for layer-by-layer prompt reads. With `--kv-resident` only the indexer's keys (1.2 KiB a position)
grow on the card. Decode reads a query's 2,048 chosen rows over the bus; a layer-by-layer read holds one layer's rows
on the card at a time. At the same expert placement the output is the same with and without it. Where the card has no room
for the prompt path's chunk buffers, they live in the head's 1.5 GiB through a read (the read never computes logits), and the
head is read back from the pack before the next window's logits, in under 2 s. The output is the same either way. On a 12 GB
card, with `--spec 4` and vision:

| `--max-context` | `--kv-resident` | Expert slots | Long prompts |
| --- | --- | --- | --- |
| 131,072 | 0 | 666 | layer by layer |
| 131,072 | 20,480 | 814 | layer by layer |
| 262,144 | 0 | 568 | layer by layer, chunks in the head's memory |
| 262,144 | 20,480 | 744 | layer by layer |
| 524,288 | 0 | 83 | in decode windows (41 tok/s) |
| 524,288 | 20,480 | 607 | layer by layer |
| 1,048,576 | 1 | 687, 1,031 in a short conversation | layer by layer, chunks in the head's memory |

With it, a 171,418-token prompt read in 155 s at 262,144 (1,107 tok/s), and a 345,708-token one in 324 s at 524,288
(1,067 tok/s), then decoded at 13.8 tok/s, 15.5 on a warm rerun. At 1,048,576 with `--kv-resident 1` and 64K groups, a
999,644-token prompt read in 729 to 730 s (1,370 tok/s; 976 to 982 s with the routed experts run chunk by chunk, 1,214
to 1,217 s before the indexer's top-k ran on a cluster of blocks a row), 147 s of it waiting on the pack's reads: the
indexer's scores grow with the square of the length.

The rows in RAM (5.1 KiB a position) and the indexer's keys take memory for the conversation, not for `--max-context`: both
grow and shrink in steps of 65,536 positions, 328 MiB of page-locked RAM and some 75 MiB of VRAM each, in 0.1 s. RAM the
conversation does not need stays the page cache's, VRAM the expert tier's: at `--max-context 1048576` the tier has 1,031
slots up to 64,512 positions, 1,008 in the next step and 687 at the whole context. The slots depend on the conversation's
length alone, so the same conversation finds the same experts on the card. When the RAM cannot be pinned within
`--ram-reserve-mib` the request is refused and the conversation stays. A layer-by-layer read's rows (48 KiB each) are pinned
for its length and given back after it, down to 192 MiB.

On four Hermes requests of 34K to 47K tokens at `--max-context 1048576 --kv-resident 1 --spec 4` (two sessions each, GPU
power limit 130 W), against the same engine with both reserved for the whole context:

| Memory for | Decode | Major faults a token | Expert tier hit rate | A turn's 1.8K / 5.6K new tokens read in |
| --- | --- | --- | --- | --- |
| the conversation | 18.7 and 19.3 tok/s | 76–151 | 20–26% | 11.3–11.8 s / 11.6–12.3 s |
| the whole context | 11.2 and 12.0 tok/s | 208–295 | 12–13% | 14.1 s / 14.4–16.7 s |

## Experts

- **VRAM:** what the card has left after the dense weights, the KV cache and the prompt path holds experts, filled from routing as
  the conversation goes, or from a profile.
- **RAM:** the operating system's page cache over the pack. On a 30 GB machine neither the pinned RAM
  copy (`--resident-budget-gib`) nor the application cache (`--direct-cache-gib`) beat it; both are measured below.
- **SSD:** the rest, read per decode window.

Measured on an RTX 5070 Ti Laptop (12 GB), 30 GB of RAM and an NVMe SSD, with a 4,770-token code prompt and a learned profile:

| RAM tier | Decode | Prompt |
| --- | --- | --- |
| page cache (default) | 23.3 tok/s | 9.8 s |
| `--direct-cache-gib 8` | 13.6 tok/s | 30.8 s |
| `--direct-cache-gib 8 --resident-budget-gib 8` | 19.6 tok/s | 28.9 s |

The replies were byte-identical across the three arms.

The pinned copy alone, on twelve Hermes requests of 34K to 60K tokens with `--kv-resident 1 --spec 4` (GPU power limit
115 W, six sessions of four requests each, every request in two sessions, the order balanced):

| RAM tier | Decode | Major faults a token | Same reply in both sessions |
| --- | --- | --- | --- |
| page cache (default) | 14.4–22.1 tok/s | 69–121 | 12 of 12 |
| `--resident-budget-gib 6` | 14.7–22.4 tok/s | 63–84 | 1 of 12 |

At equal reply lengths the pinned copy took 1.01 ± 0.06 times the page cache's time a token, and the engine started 4 to
40 s later. The copy also turns on the staged PCIe share.

On the page cache, decode time goes to page faults, not to the CPU's arithmetic. The per-request log splits the pool's
layer visits by whether a page of the pack had to come from the SSD during them. On a 44,679-token Hermes context with
`--spec 4`, two thirds of the visits faulted (about 7 pages each) and took 3–4 ms, against 1.0 ms for a clean visit,
which is 75–85% of the pool's time. Two read-aheads were measured against this and lost; neither is in the engine:

| Same context, a prompt read then a warm rerun | Decode |
| --- | --- |
| page cache (default) | 19.3–21.0, warm 24.0–27.0 tok/s |
| page cache, the layer two ahead predicted on the GPU and its missing pages hinted (`MADV_WILLNEED`) | 13.5–21.4, warm 23.6–26.1 tok/s |
| `--direct-cache-gib 16` | 14.4, warm 14.9 tok/s |
| `--direct-cache-gib 16`, the same prediction into Flash-Next's read-ahead | 16.8, warm 11.9 tok/s |

The prediction covers about 60% of the experts a layer computes on the CPU. On the page cache, the wrong 40% read
about 80 MB a token that nothing uses. The direct cache misses whole experts, about 155 MB a token from the SSD, where
the page cache misses a few MB of pages. Its pool runs clean at 17 ms a token, but the reads cost 35–60 ms.

## Prompts

Prompts of 256 tokens or more are read one layer at a time: each layer's 512 experts are copied to the card once per group of up
to `--prefill-layer-major` rows, through the VRAM tier's slots, which get their experts back after. A layer's routed experts
run for 4,096 rows at a time, not for each 512-row chunk: a block's MoE reads its rows before its mixer, so the pass before
computes their router choices and latent rows. Each expert's weights are read once for some 80 rows instead of 10. The output
is the same. Shorter prompts are read in decode windows. A 4,770-token prompt reads in 9.2 to 9.8 s
(about 500 tok/s); in decode windows the same prompt took four times as long.

The server reads a prompt in one pass even where it keeps checkpoints inside it (a turn's start, a picture's end): the
chunks are cut there, and each DeltaProduct layer's state is copied to pinned RAM as its pass leaves the position. A
33,507-token Hermes prompt with a checkpoint at 23,241 read in 30.1 s with 64K groups (1,115 tok/s, 44.6 GiB of experts
once) against 42.8 s in two passes; a conversation resumed from the inner checkpoint gives the same reply as a cold read.

Groups of 131,072 rows are not worth it (30 GiB of RAM, `--max-context 1048576 --kv-resident 1`, GPU power limit 130 W, two runs
each, the same output): prompts of 80K and 84K tokens read 4 to 5 s faster than with 65,536 and decoded as fast, but a
130,900-token prompt, whose rows pin 6 GiB, read only 1 to 3 s faster and then decoded at 25.8 tok/s against 28.0 to 29.3.

A pass copies all 44.6 GiB of experts whatever the prompt's length, so a short follow-up costs about as much as the copy.
The stager reads an expert from the drive unbuffered unless the OS file cache holds half of it or more. Then it asks the
drive for the missing pages alone, all of a layer's at once, and copies the expert from RAM. After a decode the file
cache holds about 22 GiB of the pack, mostly as partial experts: about 6,900 of a pass's 14,848 experts come from RAM,
with 1–2 GiB of their pages read in. On a 44,679-token Hermes conversation, after its decode:

| Follow-up | Copied from the drive only | Half-cached experts from RAM |
| --- | --- | --- |
| 3,036 new tokens | 17.4, 17.5 s | 9.7, 10.0 s |
| 5,436 new tokens | 17.4, 20.0 s | 9.7, 10.5 s |
| 29,983 new tokens | 27.8, 28.2 s | 25.2, 25.6 s |
| 32,549 new tokens | 31.4, 30.3 s | 27.4, 27.3 s |

A fresh engine's first prompt finds little of the pack cached: the engine's pinned RAM pushes it out.

## Drafting

`--spec 4` drafts up to three tokens with the MTP block. Each draft step runs only while the window policy can still verify
the draft before it, so a round runs about two steps of three. On a replay-ab Hermes point (33,507-token context, seed 1000)
in steady drive state: spec 0 17.3 to 17.6 tok/s, spec 2 19.3, spec 4 19.8 to 21.0. Drive slow phases swing every setting
(9.4 to 19.3 tok/s for the same spec 2 run). At temperature 1.0 drafting changes the reply against spec 0, as a verify
window's arithmetic differs from a single row's; the replies follow the model's distribution either way.

## Images

`vision: dynamic` (or `--vision` on the engine) runs the Pixtral tower on the card. It borrows the VRAM tier's slots for the
encode and reads the tower's 3.27 GB of BF16 weights from the pack, one layer ahead of the one computing. Pictures are sized as
the release's processor sizes them: at most 1,540 pixels a side, in 28-pixel tokens. A picture's tokens are its rows of
`[IMG]` with `[IMG_BREAK]` after each row and `[IMG_END]` last.

- A 448 x 336 picture (16 x 12 tokens) encodes in 1.7 s.
- Against an fp32 reference of the release's tower on a 168 x 112 picture: cosine similarity at least 0.998 per row, relative
  L2 error 2.1%. That is the BF16 activations between the tower's products.

## Quality

Scored with the [quality suite](../precision/quality-suite.md), all 417 conversations, assistant rows, against the
release as published (MXFP4 experts, MXFP8 and BF16 for the rest, BF16 KV) in Mistral's vLLM fork. The release has no
BF16 experts, so this is the distance to the release, not to BF16.

| Kind | Rows | KLD | Top-1 | PPL ratio |
| --- | --- | --- | --- | --- |
| all | 491,059 | 0.0080 ± 0.0002 | 97.00 ± 0.07% | 1.0067 ± 0.0003 |
| chat | 278,295 | 0.0091 ± 0.0003 | 96.55 ± 0.10% | 1.0078 ± 0.0004 |
| code | 115,312 | 0.0052 ± 0.0002 | 97.89 ± 0.08% | 1.0039 ± 0.0004 |
| multilingual | 65,485 | 0.0091 ± 0.0006 | 96.86 ± 0.14% | 1.0079 ± 0.0007 |
| long | 12,530 | 0.0086 ± 0.0003 | 97.26 ± 0.12% | 1.0064 ± 0.0006 |
| reasoning | 10,297 | 0.0019 ± 0.0001 | 98.97 ± 0.11% | 1.0008 ± 0.0003 |
| tools | 9,140 | 0.0049 ± 0.0003 | 97.90 ± 0.16% | 1.0052 ± 0.0008 |

- The KLD is 0.0026 over the first 64 positions, about 0.008 from position 256 on, and does not grow further.
- The scores published with the reference file, for a pack whose mixers and head are MXFP8, are KLD 0.0060 and top-1
  97.31%. The 0.002 above them is not explained yet.
- Two engine runs give the same rows bit for bit when the expert placement is the same (`--expert-profile`).
- Reference: `ref_mistral5_nano_assistant.safetensors`, SHA-256
  `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76`, thinking on, effort `low`.
- Command: `basalt-bench --model MODEL.basalt --quality REF --quality-max-context N -- --kv fp8 --kv-resident 1 --spec 4
  --expert-profile FILE`, N 5,120 for the conversations up to that length and 34,816 for the 8 longer ones.

## Limits

- One card: `gpu` with two or more is refused.
- One conversation at a time: `--parallel` above 1 is refused, and a request from another conversation replaces the
  current one. Its checkpoints go with it, as there is no conversation cache in RAM or on disk.
- `--idle-sleep`, parking (`model-cache-mib`) and `POST /v1/vram` do not work with it; `--idle-unload` does.
- Images need `vision: dynamic`: the encoder is part of the engine, with no sidecar for another card or the CPU. Video
  is refused.
