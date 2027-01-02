# Qwen4-35B-A3B

The fast one: 40 layers with 256 experts each. All 16.9 GiB of experts fit in VRAM and RAM of the reference machine, so the SSD is
quiet after the start. It is Flash-Next's smaller sibling and takes the same options. Compared with the others:
[models](index.md).

## Pack

The pack with NVFP4 experts: projections in Q6_K, the other dense weights in BF16, a drafter, a vision tower, and the n-gram
table in Q8_0. Its metadata
names it `qwen4exp`. The converter in this repository does not write it; upstream's does, from Qwen's BF16 checkpoint
([jesdga95/basalt](https://github.com/jesdga95/basalt)). The optional DFlash section such a pack may have is not used.

The converter here also writes Qwen's FP8 checkpoint as it is ([model file](../model-file.md#qwen4-35b-a3b-pack)). That pack names itself
`qwen4moe`. Full FP8 pack loading is a known unsupported gap in `basalt-next`: the FP8 kernels and format tests are present, but the pack
is not a supported runtime input. Use the NVFP4 pack above.

## Settings for 12 GB of VRAM and 32 GB of RAM

```json
{ "model": "models/qwen4-a3b-nvfp4.basalt", "max-context": 262144, "kv": "nvfp4", "kv-resident": 32768,
  "ram-reserve-mib": 512, "vision": "dynamic", "expert-profile-save": "models/qwen4-a3b.prof" }
```

- **The profile matters.** No ranking ships for this model, and without one there is no RAM copy of the experts. The first run is
  slower: VRAM fills as the conversation goes. It learns a ranking and writes it to `expert-profile-save`. From the second start on, the best 31% are in VRAM and the RAM copy holds
  15.4 GiB, nearly all the rest.
- **`resident-budget-gib` is left out**, so the RAM copy takes what fits.
- **Swaps stay on** (`adapt-swaps`, 8 by default): bringing an expert in from RAM is cheap.
- **`kv` `nvfp4`** is the smallest form of the caches. With `kv-resident` 32768 the first 32,768 positions are on the card and the rest
  in RAM.
- **`max-context`** goes up to 1,048,576.

## Speed

Recorded requests of a coding agent on the reference machine (12 GB laptop card, power limit 130 W), one after the other:

| Prompt | Read in | Decode | Drafts accepted |
| --- | --- | --- | --- |
| 47,846 tokens | 14.1 s | 85 tok/s | 76% |
| 2,108 more | 0.9 s | 88 tok/s | 70% |
| 36,380 tokens | 10.3 s | 120 tok/s | 75% |
| 6,298 more | 2.1 s | 93 tok/s | 77% |

## Quality

Against the BF16 model with the [quality suite](../precision/quality-suite.md), the assistant's tokens of all 417 conversations
(205,459 rows, int8 caches):

| Pack | Scored with | KLD | Same first choice | PPL ratio |
| --- | --- | --- | --- | --- |
| NVFP4 | an upstream build | 0.0894 ± 0.0045 | 92.86 ± 0.27% | 1.0670 ± 0.0035 |
| FP8 | the previous engine | 0.0372 ± 0.0020 | 95.55 ± 0.18% | 1.0107 ± 0.0008 |

The FP8 row is a historical measurement, not a `basalt-next` result.

`basalt-next` agrees with the upstream build on the smoke slice (13,288 rows of the NVFP4 pack): 0.0727 against 0.0734, 93.6%
against 93.7%.
