<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt runs mixture-of-experts models that are several times larger than the graphics card, and larger than the RAM too, on
one laptop. The experts a conversation uses most stay in VRAM, the next ones in RAM, and the rest are read from the SSD
while the model writes. A server speaks the OpenAI and Anthropic APIs and has a web page.

It is made for one kind of machine: Linux, one NVIDIA Blackwell card with 12 GB, about 32 GB of RAM and an NVMe SSD.

> **A fork.** This project started from [jesdga95/basalt](https://github.com/jesdga95/basalt) 0.6.0 and is developed on its
> own: fewer models, one card, a new engine. [What is different](#what-is-different-from-upstream).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

## Models

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
|---|---|---|---|
| Pack | EXL3, 4.18 bits a weight | NVFP4 experts | MXFP4 experts, as released |
| Size of the experts | 57.6 GiB | 16.9 GiB | 46.2 GiB |
| Where the experts are | VRAM, RAM and SSD | VRAM and RAM | VRAM, RAM and SSD |
| Context | 262,144, further with YaRN | 1,048,576 | 1,048,576 |
| Drafting (MTP) | yes | yes | yes |
| Input | text, images, video | text, images, video | text, images |
| Requests at once | up to 8 | up to 8 | one |
| Guide | [Flash-Next](docs/models/qwen38-flash-next.md) | [Qwen4 A3B](docs/models/qwen4-35b-a3b.md) | [Mistral 5 Nano](docs/models/mistral5.md) |

Several models can share one server. One is loaded at a time, and a request's `model` field picks it
([router](docs/configuration/models.md)).

## Speed

Recorded requests of a coding agent, with its tools, replayed on an RTX 5070 Ti Laptop (12 GB, power limit 130 W), a Core Ultra 9
275HX, 30 GB of RAM and an NVMe SSD without DRAM:

| | Flash-Next | Qwen4 A3B | Mistral 5 Nano |
|---|---|---|---|
| First prompt | 47,846 tokens in 47 to 52 s | 47,846 tokens in 14 s | 44,878 tokens in 26 to 27 s |
| Next turn | 2,108 new tokens in 17 to 20 s | 2,108 new tokens in 0.9 s | 1,830 new tokens in 10 to 11 s |
| Decode, tok/s | 6.5 to 13.2, median 11.6 | 85 to 120 | 9.7 to 20.9, median 20.7 |
| Requests | 8 in 2 sessions | 4 in 1 session | 8 in 2 sessions |

Flash-Next and Mistral 5 Nano wait for the SSD, so their speed moves with the drive's own state: the same request can take
twice as long in one session as in the next.

## Quick start

You need Linux x86-64 with AVX2, a Blackwell card (compute capability 12.0) with an R580 driver or newer, CUDA 13, GCC 13+,
CMake 3.24+ and Python 3.10+ ([platforms](docs/platforms.md)).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build -j 8
pip install -r requirements.txt
```

Build a pack from the model's checkpoint ([model file](docs/model-file.md)):

```sh
python3 tools/convert/convert.py --checkpoint Qwen3.8-Flash-Next-exl3 --out models/flash-next.basalt
```

Write `basalt_config.json`, which git ignores. [`basalt_config.example.json`](basalt_config.example.json) has all three
models with settings for a 12 GB card:

```json
{
  "version": 2,
  "models": [{ "model": "models/flash-next.basalt", "max-context": 262144, "kv": "int8", "kv-resident": 1,
               "spec": 2, "adapt-swaps": 0, "resident-budget-gib": 7.5, "direct-cache-gib": 8,
               "read-ahead": "gpu" }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt-next serve --config basalt_config.json
```

The server listens on `127.0.0.1`. Open its address for the web page, or point a client at `/v1`.

## How it works

- **Three places for the experts.** VRAM holds the most used ones, RAM the next, the SSD all of them. Which experts are
  where follows what the conversation routes to ([expert tiers](docs/architecture/expert-tiers.md)).
- **Both processors compute.** The GPU runs everything except the experts it has no room for. The CPU computes those from RAM
  while the GPU waits, so few weights cross the bus while the model writes.
- **Reading ahead.** While the CPU works on a layer of Flash-Next, the GPU guesses which experts a later layer will want, and
  the SSD starts on them.
- **Prompts layer by layer.** A long prompt goes through the model one layer at a time, so each layer's experts are read
  once for tens of thousands of tokens.
- **Memory follows the conversation.** The attention caches take what the conversation needs, not what the longest context
  would. The rest of the card holds experts. With `kv-resident` the caches live in RAM instead.
- **Drafting.** The model's own MTP block guesses the next tokens and the model checks them in one pass.
- **Exact by default.** Options that trade accuracy for speed exist, are off, and are named in a warning when used.

The engine is written as [data, calculations and actions](docs/architecture/index.md): what to do is computed by plain
functions with CPU tests, and small executors carry it out.

## What is different from upstream

| | This fork |
|---|---|
| Engine | `basalt-next`, written anew in layers. The engine it replaces, `basalt`, is still built ([the older engine](docs/building.md#the-older-engine)) |
| Added | Mistral 5 Nano, EXL3 packs, layer by layer prompts, the application cache for experts from the SSD, read-ahead on the GPU, attention caches in RAM at any context |
| Removed | the other models, several GPUs, AVX-512 kernels, Windows and Arm64, release archives |
| Releases | none: `main` is the current version. Upstream's release notes are [upstream](https://github.com/jesdga95/basalt/releases) |

Upstream is the better choice for a desktop with a large card or several, or for a model that is not in the table above.

## Documentation

- **Run it:** [running](docs/running.md), [configuration](docs/configuration/index.md),
  [examples](docs/configuration/examples.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [documents](docs/configuration/documents.md),
  [image sources](docs/configuration/image-sources.md), [platforms](docs/platforms.md).
- **The models:** [compared](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md),
  [Qwen4 A3B](docs/models/qwen4-35b-a3b.md), [Mistral 5 Nano](docs/models/mistral5.md), [the `.basalt` file](docs/model-file.md),
  [precision and quality](docs/precision/index.md).
- **Work on it:** [building and testing](docs/building.md), [architecture](docs/architecture/index.md),
  [measuring](docs/configuration/diagnostics.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo, which this project forks, and
  [Strata](https://github.com/Niko1221/Strata), which Basalt forks (both MIT);
  [Infernix](https://github.com/Wallawalla47/Infernix) (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted;
  [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); ideas from [NInfer](https://github.com/Neroued/ninfer).
  Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models and formats:** [Qwen](https://huggingface.co/Qwen) and [Mistral AI](https://huggingface.co/mistralai), under the licences
  on their cards; [ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s EXL3; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4
  checkpoints; [Unsloth](https://huggingface.co/unsloth)'s GGUFs.

## License

MIT, see [LICENSE](LICENSE).
