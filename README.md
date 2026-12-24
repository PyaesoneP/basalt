<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

> **Fork:** this is [PyaesoneP/basalt](https://github.com/PyaesoneP/basalt), a maintained fork of
> [jesdga95/basalt](https://github.com/jesdga95/basalt) reduced to one machine's engine: the model set is cut to
> **Qwen3.8-Flash-Next (EXL3)**, **Qwen4-35B-A3B (FP8)** and **Mistral 5 Nano**, and ~209k lines of the other ten
> models' code are gone. Upstream stays reachable as the `upstream` remote and is merged in regularly.

Basalt is a local inference engine for mixture-of-experts models: **Qwen3.8-Flash-Next**, **Qwen4-35B-A3B** and
**Mistral 5 Nano** ([models](docs/models/index.md)). It runs on an NVIDIA Blackwell GPU (sm_120) on Linux x86-64, with the experts that do not fit in VRAM in
system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs.

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

## Requirements

- Linux x86-64 with AVX2 (AVX-512 used when present) and an NVIDIA Blackwell GPU, compute capability 12.0 ([platforms](docs/platforms.md)).
- CUDA 13.
- CMake 3.24+, GCC 13+, Python 3.10+, and enough system RAM for the experts that do not fit in VRAM.

## Quick start

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build -j                  # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
pip install -r requirements.txt
```

A pack is built from the model's checkpoint with `tools/convert/convert.py` ([model file](docs/model-file.md)). Put the settings in
`basalt_config.json`, which git ignores (`basalt_config.example.json` is a two-model starting point):

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-EXL3-4.18bpw.basalt", "kv": "int8" }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

## Models

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Architecture id | `qwen4exp` | `qwen4moe` |
| Packs | EXL3 experts, or NVIDIA's NVFP4 and Unsloth's GGUF types | FP8 block-128 experts and BF16 dense weights, as the checkpoint stores them; only the hyper-connections are 8-bit |
| Experts | 512 per layer, top-10 | 256 per layer, top-8 |
| Drafting | MTP, on by default | none upstream; this fork's pack carries an attached MTP drafter |
| Guide | [guide](docs/models/qwen38-flash-next.md) | [models](docs/models/index.md) |

All models compared: [models](docs/models/index.md).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [expert tiers](docs/architecture/expert-tiers.md),
  [serving](docs/architecture/serving.md), [adding a model](docs/architecture/adding-a-model.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and ideas from [NInfer](https://github.com/Neroued/ninfer). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints; [ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s EXL3 format.


## This fork

Targets one box: RTX 5070 Ti Laptop (12 GB), Core Ultra 9 275HX, 30 GB RAM, a DRAM-less NVMe. Decode there is
SSD-bound, so the local lineage is about reading fewer bytes and reading them earlier. Measured end to end on
replays of real agent turns; the full record is `optimization-log.md` in the working tree (untracked).

Scope, versus upstream:
- **Only three models remain.** Upstream's engine serves 12; ten of them (DeepSeek-V4.1, Qwen3.8-27B,
  Qwen3.6-35B-A3B, Hy4, Inkling-2, ERNIE-5.5, Gemma-4 x3, GLM-5.3) have no code, bench data or docs here: 831 files,
  ~209k lines removed (`upstream/main..approx-pass`).
- **Qwen3.8-Flash-Next runs on this fork's own `qwen4exp` implementation** (219 src files) with EXL3 experts -
  upstream's Flash-Next is a different codebase and nothing cross-cherry-picks between the two.
- **Qwen4-35B-A3B runs as FP8 block-128 through this fork's mapped-pack path** (`qwen4moe` lives inside
  `src/models/qwen4exp/`), with the app cache, re-rank and attached drafter described below. Upstream has neither
  this pack path nor a drafter for A3B.
- **Mistral 5 Nano runs on its own code in `src/models/mistral5`**, over the fork's expert tiers and layer-major prompt
  reads ([its page](docs/models/mistral5.md)).

| Branch | vs `upstream/main` | What |
|---|---|---|
| `approx-pass` | 106 commits | served engine: GPU approximate-pass read-ahead (+10% decode), MTP drafting for EXL3, the app cache and re-rank for mapped (FP8/NVFP4) packs, the A3B drafter attached in place |
| `exl3` | 96, merged into `approx-pass` | EXL3 SSD stack: layer-major prompt reads (740 tok/s prefill), per-size cache slots, RAM re-rank, MTP for EXL3 |
| `main-old` | 5 | the old pre-rewrite `main` lineage (pf-reread ancestors) |

Result on the 12-turn agent replay (12-11 baseline → 12-13, measured): Flash-Next EXL3 8.0 → ~12.5 tok/s,
Qwen4-35B-A3B-FP8 19.9–24.4 → 29–32.6 tok/s, with greedy-identical replies for the lossless changes and a KLD
gate on the served settings.

Fork-specific behaviour:
- `--read-ahead gpu`: while the CPU pool computes a layer, the idle GPU reruns the next two layers approximately
  (shared expert only) and its router logits pick the experts to read ahead. Flash-Next only; `gpu` is the only value. The
  learned predictor it replaced (`--read-ahead FILE`, `--read-ahead-train`) measured no decode win and is gone.
- `--direct-cache-gib` gives mapped packs (FP8/NVFP4) the unbuffered application cache, lendable prompt rows, and
  the per-request RAM re-rank, previously EXL3-only.
- `--prefill-layer-major N` reads a long prompt in groups of up to N tokens, layer by layer, so each layer's experts
  stream once per group.
- `--route-skip-uncached W` (lossy, off): a decode window skips a light expert only the SSD holds.
- `--pcie-frac F` fixes the share of missed experts the GPU reads over PCIe instead of the start's link probe.
- A model entry may name its own `engine-bin`, so one server can run models on different engine builds.
- An EXL3 pack is made from turboderp's checkpoint alone and holds every tensor as stored (lossless), with the
  checkpoint's own drafter and vision tower. It drafts over the whole EXL3 output head, or over a draft vocabulary's rows
  requantized to Q8_0 when the pack has one. Wider windows round EXL3 experts differently, so `--spec 1` is its plain decode.
- The local `Qwen4-35B-A3B-FP8.basalt` pack carries an appended drafter and a rebuilt `hc8` (appendix sections;
  undo files live outside the repo). Engine commits `22a4522cd` and `8117f4fa8` are required to read it.
- The upstream EXL3 code is a different lineage; nothing cross-cherry-picks between the two.

## License

MIT, see [LICENSE](LICENSE).
