<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

> **Fork:** [PyaesoneP/basalt](https://github.com/PyaesoneP/basalt) started from
> [jesdga95/basalt](https://github.com/jesdga95/basalt) and is developed on its own, for one kind of machine: a laptop
> card with 12 GB, where most of a model's experts stay on the SSD ([this fork](#this-fork)).

Basalt is a local inference engine for three mixture-of-experts models: **Qwen3.8-Flash-Next**, **Qwen4-35B-A3B** and
**Mistral 5 Nano** ([models](docs/models/index.md)). One engine runs all three on an NVIDIA Blackwell GPU (sm_120) on
Linux x86-64, with the experts that do not fit in VRAM in system RAM and on the SSD. The two Qwen4 models can use more
GPUs. The server speaks the OpenAI and Anthropic APIs.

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

A pack is built from the model's checkpoint with `tools/convert/convert.py` ([model file](docs/model-file.md)). Put
the settings in `basalt_config.json`, which git ignores (`basalt_config.example.json` is a starting point with all
three models):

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

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
|---|---|---|---|
| Architecture id | `qwen4exp` | `qwen4moe` | `mistral5` |
| Packs | EXL3 experts, or NVIDIA's NVFP4 and Unsloth's GGUF types | FP8 block-128 experts and BF16 dense weights, as the checkpoint stores them; only the hyper-connections are 8-bit | MXFP4 experts as released, BF16 mixers and head |
| Experts | 512 per layer, top-10 | 256 per layer, top-8 | 512 per layer, top-10 |
| Context | up to 262,144, further with YaRN | as Flash-Next | up to 1,048,576 |
| Drafting | MTP, on by default | MTP, when the pack carries a drafter | MTP, with `--spec` |
| Images, video | both | both | images |
| GPUs, parallel requests | several, up to 8 | as Flash-Next | one, one |
| Guide | [guide](docs/models/qwen38-flash-next.md) | [models](docs/models/index.md) | [guide](docs/models/mistral5.md) |

All settings compared: [models](docs/models/index.md).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [Mistral 5
  Nano](docs/models/mistral5.md), [the `.basalt` file](docs/model-file.md), [file format
  changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [expert tiers](docs/architecture/expert-tiers.md),
  [serving](docs/architecture/serving.md), [adding a model](docs/architecture/adding-a-model.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and ideas from [NInfer](https://github.com/Neroued/ninfer). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen) and [Mistral AI](https://huggingface.co/mistralai), under the
  licences on their cards; [Unsloth](https://huggingface.co/unsloth)'s GGUFs;
  [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s EXL3 format.

## This fork

Tuned for one machine: an RTX 5070 Ti Laptop (12 GB), a Core Ultra 9 275HX, 30 GB of RAM and an NVMe SSD without DRAM.
Decode there waits on the SSD, so the work is about reading fewer bytes and reading them earlier. The code of the
other models the original project runs is gone, and everything is on `main`.

Two requests of a replayed agent conversation, on that machine:

| | Flash-Next, EXL3 4.18 bpw | Mistral 5 Nano |
|---|---|---|
| First prompt | 47,846 tokens in 87 to 88 s | 44,878 tokens in 26 to 28 s |
| Follow-up | 2,108 new tokens in 21 s | 1,830 new tokens in 9 to 11 s |
| Decode | 10.1 to 12.8 tok/s | 15.1 to 22.5 tok/s |
| Sessions | 2 | 4 |
| GPU power limit | 115 W, as read at the start | 130 W |

Decode varies this much between sessions of the same engine.

What it does for a model larger than the machine's memory:

- **Layer by layer prompts** (`--prefill-layer-major`, all models): a long prompt is read in groups, each group one
  layer at a time, so a layer's experts are copied to the card once per group.
- **Memory that follows the conversation:** the caches take memory for the conversation, not for the longest context.
  On the card the rest goes to the expert cache; with Mistral 5 Nano's rows kept in RAM (`--kv-resident`), the rest of
  the RAM stays page cache.
- **Application cache** (`--direct-cache-gib`): experts from the SSD, read unbuffered and side by side. Before each
  request the RAM copy takes the ones the last requests routed most. The Qwen4 models gain from it; Mistral 5 Nano is
  faster on the page cache.
- **Read-ahead** (`--read-ahead gpu`, Flash-Next): while the CPU computes a layer, the GPU runs the next two
  approximately and reads the experts they pick.
- **Drafting from the checkpoint's own MTP block**, for EXL3 packs and for Mistral 5 Nano.
- **Packs as stored:** an EXL3 pack holds every tensor of its checkpoint unchanged, with its drafter and vision tower.

How the parts fit together: [expert tiers](docs/architecture/expert-tiers.md).

## License

MIT, see [LICENSE](LICENSE).
