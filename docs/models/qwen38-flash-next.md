# Qwen3.8-Flash-Next

The largest of the three models: 48 layers with 512 experts each, 57.6 GiB of them in the 4.18-bit EXL3 pack. On a machine with 12 GB of
VRAM and 32 GB of RAM about a third fits in memory, so the SSD takes part in every token. Compared with the others:
[models](index.md). Rounding: [precision](../precision/qwen38-flash-next.md).

## Pack

The EXL3 pack holds every tensor as turboderp's checkpoint stores it, with its drafter, its vision tower and the n-gram table.
[How to build it](../model-file/qwen38-flash-next.md#flash-next-exl3-pack). The engine also takes packs with NVIDIA's NVFP4 experts and
Unsloth's GGUF types, which are not tested here end to end.

## Settings for 12 GB of VRAM and 32 GB of RAM

```json
{ "model": "models/flash-next.basalt", "max-context": 262144, "kv": "int8", "kv-resident": 1, "spec": 2, "adapt-swaps": 0,
  "resident-budget-gib": 7.5, "direct-cache-gib": 8, "read-ahead": "gpu", "prefill-layer-major": 65536,
  "ram-reserve-mib": 512, "vision": "dynamic" }
```

| Setting | Why |
| --- | --- |
| `kv-resident` 1 | The attention rows stay in RAM, and the card holds 1,720 experts at 262,144 positions |
| `resident-budget-gib` 7.5 | The most used experts beside the card's, locked in RAM. The card reads some of them itself |
| `direct-cache-gib` 8 | Experts from the SSD. Before each request the RAM copy takes over the ones used most |
| `read-ahead` | The SSD starts on the experts of a later layer while the CPU computes this one |
| `spec` 2 | One draft a window. More drafts bring in more experts from the SSD than they save |
| `adapt-swaps` 0 | An expert from the SSD costs more to swap in than it saves |
| `prefill-layer-major` 65536 | Long prompts read each layer's experts once for 65,536 tokens |

## Where the experts are

With these settings at a short context:

| Place | Experts | Computed by |
| --- | --- | --- |
| VRAM | about 1,800 to 2,000, 4.2 to 4.6 GiB | the card |
| RAM copy | 7.5 GiB | the CPU, and the card over PCIe |
| Application cache | 8 GiB, and a segment that prompts borrow | the CPU |
| SSD | all | read into the application cache |

## Attention caches in RAM

The same requests with the caches in VRAM and in RAM, on the reference machine (power limit up to 140 W):

| | 131,072 positions, in VRAM | 262,144, in RAM |
| --- | --- | --- |
| Expert slots at the full context | 1,207 | 1,720 |
| Prompts of 36K and 48K tokens | 1,030 tok/s | 1,059 tok/s |
| Decode after them | 6.4 to 14.4 tok/s | 11.1 to 14.0 tok/s |
| A prompt of 196,970 tokens | does not fit | 187 s, then 15.1 tok/s |

The spread on the left includes slow phases of the drive. RAM is tight on the right: 1.7 GiB were free after the longest prompt.

## Prompts

A prompt is read layer by layer in groups of up to `prefill-layer-major` tokens. In a group each layer's experts are read once and
the rows wait in RAM. New parts of up to 64 tokens go through decode windows. Running state is saved at the last turn, at the end
of the system prompt, and every 16,384 new tokens, so an edited or branched conversation continues from there.

## Drafting

The pack's own MTP layer drafts over the whole output head. `--spec` sets the window: 8 by default, which suits a machine whose
RAM holds the experts. When the last three tokens occurred before, the tokens that followed can serve as drafts instead
(`--suffix-draft`). Structured text drafts best and prose least.

## Images and video

`"vision": "dynamic"`. The EXL3 tower has no encoder outside the engine, so a GPU number and `cpu` are refused. Video needs FFmpeg on the
machine ([video](../running.md#video)).
