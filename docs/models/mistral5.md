# Mistral 5 Nano

Mistral's preview release
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)), architecture id
`mistral5`: 44 blocks with 32 DeltaProduct mixers, 8 sparse attention layers and 4 dense MLPs. 28 layers have 512 experts each, 10 of
them used for a token. Compared with the others: [models](index.md).

The pack keeps the experts in MXFP4 (46.2 GiB) and the mixers, the head and the vision tower in BF16, as the release stores them.
The converter needs the release alone ([model file](../model-file.md#mistral-5-pack)).

## Settings for 12 GB of VRAM and 32 GB of RAM

```json
{ "model": "models/mistral5-nano.basalt", "max-context": 1048576, "kv": "fp8", "kv-resident": 1, "spec": 4,
  "prefill-layer-major": 65536, "vision": "dynamic", "expert-profile": "data/profiles/mistral5-29x512.prof",
  "expert-profile-save": "models/mistral5.prof" }
```

| Setting | Why |
| --- | --- |
| `kv-resident` 1 | The attention rows stay in RAM, and the card goes to the experts |
| `spec` 4 | Up to three drafts from the MTP block. It is off unless asked for |
| `prefill-layer-major` 65536 | A long prompt copies the experts once for 65,536 tokens |
| no `resident-budget-gib`, no `direct-cache-gib` | The page cache serves this model's experts faster ([measured](#experts)) |
| the profile | The best experts are in VRAM from the start. Without one, free slots fill as windows route |

Reasoning effort is `low`, `high` or `max` (`none` runs as `low`, `medium` as `high`). Prompts are written as the release's tokenizer writes
them, tools as `[TOOL_CALLS]NAME[ARGS]{...}`. Pictures go in user turns and tool results.

## Memory

A position takes 5.1 KiB of attention rows and 1.2 KiB of index. The index is always on the card. The rows are too, unless
`kv-resident` puts them in RAM. Both take memory for the conversation, in steps of 65,536 positions.

With the settings above there are 1,095 expert slots in a short conversation and 751 at the full 1,048,576 positions. The slots depend
on the conversation's length alone, so the same conversation finds the same experts on the card.

What this is worth, on four requests of 34K to 47K tokens (`--max-context 1048576`, power limit 130 W):

| Memory for | Decode | A turn's 1.8K / 5.6K new tokens read in |
| --- | --- | --- |
| the conversation | 18.7 and 19.3 tok/s | 11.3 to 11.8 s / 11.6 to 12.3 s |
| the whole context from the start | 11.2 and 12.0 tok/s | 14.1 s / 14.4 to 16.7 s |

## Experts

VRAM holds about 7% of them. The rest come from the page cache, or from the SSD into it. The CPU pool's time is mostly page
faults: on a 44,679-token conversation two thirds of its layer visits touched a page that was not in RAM, about seven of them, and
those visits took 3 to 4 ms against 1.0 ms for a clean one.

The other tiers were measured and lost, on the reference machine with a 4,770-token prompt:

| RAM tier | Decode | Prompt |
| --- | --- | --- |
| page cache | 23.3 tok/s | 9.8 s |
| `--direct-cache-gib 8` | 13.6 tok/s | 30.8 s |
| `--direct-cache-gib 8 --resident-budget-gib 8` | 19.6 tok/s | 28.9 s |

A pinned copy alone (`--resident-budget-gib 6`) made no difference on twelve requests of 34K to 60K tokens (power limit 115 W): 1.01 ±
0.06 times the page cache's time a token. The application cache misses whole experts where the page cache misses a few pages.
Reading ahead from a guess lost too, because the guess covers 60% of the experts and the rest are reads that nothing uses.

## Prompts

From 256 tokens on, a prompt is read layer by layer. A layer's 512 experts are copied to the card once for each group, through
slots borrowed from the VRAM tier. Below that it goes through decode windows.

Copying all experts takes about ten seconds whatever the prompt's length, so a short follow-up costs nearly as much as a
medium one:

| Prompt | Read in |
| --- | --- |
| 44,878 tokens, first turn | 26 to 27 s |
| 1,830 more | 10 to 11 s |
| 34,259 tokens, first turn | 22 s |
| 5,636 more | 11 s |

(Power limit 130 W.) An expert that the page cache holds by half or more is completed from the SSD and copied from RAM. The others are read
around the page cache.

A prompt of 999,644 tokens read in 730 s (1,370 tok/s, power limit 130 W): the index's scores grow with the square of the length.

## Drafting

`--spec` 2 to 4 drafts one to three tokens with the MTP block. On a 33,507-token context: 17.3 to 17.6 tok/s without, 19.3 with
`--spec 2`, 19.8 to 21.0 with `--spec 4`.

## Images

`"vision": "dynamic"`. The Pixtral tower (30 layers) runs on the card in slots borrowed from the expert tier, and its 3.27 GB of weights are
read from the pack one layer ahead. Pictures are sized as the release's processor does it, at most 1,540 pixels a side. One of 448 x
336 takes 1.7 s. Against the release's tower in fp32, a row's cosine similarity is at least 0.998.

## Quality

Against the release as published, in Mistral's vLLM fork, on the assistant's tokens of all 417 conversations of the [quality
suite](../precision/quality-suite.md):

| Kind | Rows | KLD | Same first choice | PPL ratio |
| --- | --- | --- | --- | --- |
| all | 491,059 | 0.0080 ± 0.0002 | 97.00 ± 0.07% | 1.0067 ± 0.0003 |
| chat | 278,295 | 0.0091 ± 0.0003 | 96.55 ± 0.10% | 1.0078 ± 0.0004 |
| code | 115,312 | 0.0052 ± 0.0002 | 97.89 ± 0.08% | 1.0039 ± 0.0004 |
| multilingual | 65,485 | 0.0091 ± 0.0006 | 96.86 ± 0.14% | 1.0079 ± 0.0007 |
| long | 12,530 | 0.0086 ± 0.0003 | 97.26 ± 0.12% | 1.0064 ± 0.0006 |
| reasoning | 10,297 | 0.0019 ± 0.0001 | 98.97 ± 0.11% | 1.0008 ± 0.0003 |
| tools | 9,140 | 0.0049 ± 0.0003 | 97.90 ± 0.16% | 1.0052 ± 0.0008 |

- The full set was scored with [the older engine](../building.md#the-older-engine). On the smoke slice (26,133 rows) the two engines give
  0.0072 and 0.0073, 97.2% and 97.1%.
- The scores published with the reference file, for a pack whose mixers and head are MXFP8, are 0.0060 and 97.31%. Where the
  difference comes from is not known.
- Reference: `ref_mistral5_nano_assistant.safetensors`, SHA-256
  `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76`, thinking on, effort `low`.

## Limits

- One conversation at a time. A request from another one replaces it, and nothing of it is parked in RAM or on disk.
- No video, and no image encoder outside the engine.
