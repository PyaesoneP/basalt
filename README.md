<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for the Qwen4 mixture-of-experts family: **Qwen3.8-Flash-Next** and
**Qwen4-35B-A3B**. It runs on an NVIDIA Blackwell GPU (sm_120) on Linux x86-64, with the experts that do not fit in VRAM in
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
`basalt_config.json`:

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
| Drafting | MTP, on by default | none (the pack has no drafter) |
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
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and ideas from [NInfer](https://github.com/Neroued/ninfer). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints; [ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s EXL3 format.


## License

MIT, see [LICENSE](LICENSE).
