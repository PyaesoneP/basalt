# Mistral 5 Nano

Mistral's preview release ([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)),
architecture id `mistral5`. It runs with the same command as any model: `basalt serve PACK`. Build it with
`-DBASALT_MODELS="qwen4exp;mistral5"` ([building](../building.md)).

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
| `--spec N` | 2 or more: windows of N rows, the MTP block drafting N - 1 tokens; off by default |
| `--expert-cache N` | the VRAM tier's expert slots (default: what the card has left) |
| `--expert-profile`, `--expert-profile-save` | the tier's routing profile: read at start, learned and saved at exit |
| `--prefill-layer-major N` | the most prompt rows that share one copy of a layer's experts (default 32,768) |
| `--prefill-chunk N` | the prompt chunk's rows (default 512) |
| `--vision` | the in-engine image encoder (the server's `vision: dynamic`) |

Reasoning effort is `low`, `high` or `max`, in the release's instruct format; tools use `[TOOL_CALLS]NAME[ARGS]{...}`.

## Experts

- **VRAM:** what the card has left after the dense weights, the KV cache and the prompt path holds experts, filled from routing as
  the conversation goes, or from a profile.
- **RAM:** the operating system's page cache over the pack. On a 30 GB machine it beat the pinned RAM copy
  (`--resident-budget-gib`) and the application cache (`--direct-cache-gib`); both are measured below.
- **SSD:** the rest, read per decode window.

Measured on an RTX 5070 Ti Laptop (12 GB), 30 GB of RAM and an NVMe SSD, with a 4,770-token code prompt and a learned profile:

| RAM tier | Decode | Prompt |
| --- | --- | --- |
| page cache (default) | 23.3 tok/s | 9.8 s |
| `--direct-cache-gib 8` | 13.6 tok/s | 30.8 s |
| `--direct-cache-gib 8 --resident-budget-gib 8` | 19.6 tok/s | 28.9 s |

The replies were byte-identical across the three arms.

## Prompts

Prompts of 256 tokens or more are read one layer at a time: each layer's 512 experts are copied to the card once per group of up
to `--prefill-layer-major` rows, through the VRAM tier's slots, which get their experts back after. Shorter prompts are read in
decode windows. A 4,770-token prompt reads in 9.2 to 9.8 s
(about 500 tok/s); in decode windows the same prompt took four times as long.

## Images

`vision: dynamic` (or `--vision` on the engine) runs the Pixtral tower on the card. It borrows the VRAM tier's slots for the
encode and reads the tower's 3.27 GB of BF16 weights from the pack, one layer ahead of the one computing. Pictures are sized as
the release's processor sizes them: at most 1,540 pixels a side, in 28-pixel tokens. A picture's tokens are its rows of
`[IMG]` with `[IMG_BREAK]` after each row and `[IMG_END]` last.

- A 448 x 336 picture (16 x 12 tokens) encodes in 1.7 s.
- Against an fp32 reference of the release's tower on a 168 x 112 picture: cosine similarity at least 0.998 per row, relative
  L2 error 2.1%. That is the BF16 activations between the tower's products.

Video is refused.
