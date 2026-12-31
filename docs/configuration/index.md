# Configuration reference

Every setting. What they mean together for a model is on [its page](../models/index.md), and ready files are in
[examples](examples.md).

- [How settings are given](#how-settings-are-given) · [Server](#server) · [Context](#context-and-attention-caches) ·
  [Experts and memory](#experts-and-memory) · [Prompts](#prompts) · [Drafting](#drafting)
- [Checkpoints and parked conversations](#checkpoints-and-parked-conversations) · [Vision](#vision) ·
  [Control vectors](#control-vectors) · [Options that change the output](#options-that-change-the-output)
- Pages of their own: [models and the router](models.md), [sampling](sampling.md), [documents](documents.md), [image
  sources](image-sources.md), [the GPU](gpus.md), [swaps](adaptive.md), [diagnostics](diagnostics.md)

## How settings are given

```sh
bin/basalt-next serve --config basalt_config.json [options]
bin/basalt-next serve MODEL.basalt [--python PY] [options]
```

A config file is one JSON object:

```json
{ "version": 2,
  "models": [{ "model": "model.basalt", "kv": "int8" }],
  "engine": { "ram-reserve-mib": 1024 },
  "server": { "port": 8080 } }
```

- `models` lists the models. A model entry takes engine options and the server options marked `entry` below.
- `engine` holds the same options for every model that knows them. A model that does not know one starts without it, and
  the start says so. An entry's own value wins.
- `server` holds what the server shares.
- Names are the options without dashes. A switch is `true`. A repeatable option takes a list.
- `model`, `engine-bin` and `image-dir` are relative to the file. The other paths are relative to the folder above `bin/`.
- The command line wins over the file. `--model` and `--alias` do not go with `--config`.
- An unknown name, or a value a model refuses, stops the start ([checks](models.md#checks-at-start)).

Engine options are those of `bin/basalt-next --help`, which also has each one's default. Some belong to one model: the tables say
**Qwen4** for the family of Flash-Next and Qwen4 A3B, and **Mistral** for Mistral 5 Nano.

## Server

Command line `--name`; the Where column says which config block takes it.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | model entry | path | required | The `.basalt` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | model entry | string | name in the file | The model name the API reports. |
| `engine-bin` | model entry | path, relative to the file | the program that runs `serve` | This model's engine. Its options are checked against that program's own list, and a missing file stops the start. |
| `host` | server | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; never without `api-key`. |
| `port` | server | integer | `8080` | TCP port. |
| `api-key` | command line | string | none | Require this key on `/v1/*` (`Authorization: Bearer` or `x-api-key`). Command line only. |
| `api-key-file` | command line | path | none | Read that key from the first line of this file, which keeps it out of the process list. Not with `api-key`. Command line only. |
| `allowed-host` | server | string, repeatable | none | Also answer to this `Host` name; `"*"` turns the check off. |
| `cors-origin` | server | string, repeatable | none | Let web pages from this origin call `/v1/*`. |
| `fit-max-tokens` | entry | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `open` | server | switch | off | Open the web page when ready. |
| `lazy` | server | switch | off | Start unloaded; load on the first request. Drops a sidecar encoder. |
| `idle-unload` | entry | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `idle-sleep` | entry | seconds | off | Sleep after this long idle: VRAM freed, RAM kept, awake again in seconds. [running](../running.md#sleep-and-unload) |
| `model-cache-mib` | server | MiB | off | Park a model the router switches away from in RAM, up to this many MiB over all parked models (least recently used out first), so switching back is a RAM copy and not an SSD load. Needs several models. [models](models.md#parking-models-in-ram) |
| `parallel` | entry | 1 to 64 | 1 | Requests served at once, each with up to the whole `max-context`. The Qwen4 family takes up to 8, Mistral 5 Nano 1; a model that takes fewer stops the start and names its limit. [slots](../running.md#several-requests-at-once) |
| `min-free-vram-mib` | entry | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `grammar` | entry | switch (`--no-grammar`) | on | Hold tool calls and JSON formats (`json_object`, `json_schema`) to their schema inside the engine. Without it, other JSON formats are refused with 400. |
| `max-payload-mib` | server | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `debug` | server | switch | off | One log line per request, and the raw model text. |
| `request-lines` | server | switch | off | Echo the per-request summary on stdout. |
| `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed` | entry | number (`top-k`, `penalty-last-n`, `seed`: integer) | the model file's `sampling`, else the engine's | Default for a request that leaves the field out. See [sampling](sampling.md). |
| `reasoning-effort` | entry | `none`, `low`, `medium`, `high`, `xhigh` or `max` | unset (the template's default) | Reasoning effort for requests that name no effort, thinking switch or budget. See [sampling](sampling.md). |
| `reasoning-budget-tokens` | entry | integer | `0` | Thinking budget for requests that name none. A request's own value wins. |
| `thinking-loop-tokens` | entry | integer | `256` | End thinking when one token repeats this many times in a row; `0` turns it off. |
| `answer-room` | entry | `auto` or integer | `auto` | Output tokens kept for closing the thinking and the answer: `auto`, or a fixed number (`0`: none). See [sampling](sampling.md#thinking). |
| `totals-file` | server | path or `none` | `<config>.totals.json` beside the config (`<config>.totals.<model>.json` per model with several) | Persistent token counts. `none` keeps none. |
| `totals-reset` | server | switch | off | Move the totals file to `.prev.json` and start counting again. |
| `cost-in`, `cost-out` | server | USD per million tokens | 0 | Prices for input and output tokens; the stats page shows the totals' cost. |
| `cost-cache-write`, `cost-cache-hit` | server | USD per million tokens | `cost-in` | Prices for newly read and reused (cached) prompt tokens. |
| `config` | command line | path | none | The config file. Command line only. |

## Context and attention caches

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `max-context` | tokens, from 1024 | 8192 | The longest conversation, prompt and reply together. The caches take memory for the conversation, not for this limit ([memory](../running.md#memory)). |
| `kv` | Qwen4: `fp16`, `int8`, `k8v4`, `q4_0`, `nvfp4`; Mistral: `fp8`, `int8` | `fp16`; Mistral `fp8` | How the attention rows are stored. Smaller ones leave more of the card to experts and round more ([cost](../precision/qwen38-flash-next.md#attention-caches)). |
| `kv-resident` | positions | 0 (all in VRAM) | The rows of the first N positions are in VRAM, the others in page-locked RAM, where the card reads them. `1` puts all of them in RAM. The index of the sparse attention stays in VRAM. |
| `rope-scaling` | `none`, `linear`, `yarn` | the pack's | Qwen4. Positions past the trained ones. It changes how every position is rotated, those of short prompts too. |
| `rope-scale` | 1 or more | the pack's, else 1 | Qwen4. By how much. |
| `rope-freq-base`, `rope-freq-scale` | number | 0 (the pack's) | Qwen4. The raw values. |
| `yarn-orig-ctx`, `yarn-ext-factor`, `yarn-attn-factor`, `yarn-beta-fast`, `yarn-beta-slow` | number | the pack's, all, 1, 32, 1 | Qwen4. YaRN's parameters, as in llama.cpp. |

## Experts and memory

How the tiers work: [expert tiers](../architecture/expert-tiers.md).

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `expert-cache` | `auto` or a count | `auto` | Experts kept in VRAM. `auto` takes what is left. A count that does not fit is refused. |
| `vram-reserve-mib` | MiB | 700 | VRAM left free, for the desktop and for programs beside the model. |
| `resident-budget-gib` | GiB | Qwen4: what fits beside 8 GiB; Mistral: 0 | The RAM copy: the most used experts that VRAM does not hold, page-locked. It needs a profile. More than there is room for is refused, with the size that fits. |
| `direct-cache-gib` | GiB | 0 (off) | The application cache: RAM for experts read from the SSD, in place of the system's page cache. |
| `read-ahead` | `off`, `gpu` | `off` | Flash-Next with `direct-cache-gib`. The card guesses at the experts of a later layer, and the SSD starts on them. The output does not change. |
| `ram-reserve-mib` | MiB | 2048 | RAM left free for the rest of the machine. `0` turns the guard off ([memory](../running.md#memory)). |
| `expert-profile` | file | Qwen4: the one in `data/profiles`, if any | Which experts start where. |
| `expert-profile-save` | file | none | What the run learned, written here. A start that finds the file places from it. Give each model its own. |
| `expert-profile-save-every` | minutes | 10 | How often it is written between requests. `0`: at the end only. |
| `adapt-swaps` | count | 8 | Qwen4. The most experts one round exchanges. `0` turns the rounds off. [Swaps](adaptive.md) |
| `adapt-every` | windows | 1 | Qwen4. Windows between two rounds. |
| `adapt-decay` | 0 to 1 | 0.85 | Qwen4. What a round leaves of the counts. |
| `pool-workers` | count | from the cores | Threads that compute experts. |
| `pool-affinity` | `auto`, `p-cores`, `all` | `auto` | The cores they are sized for. |
| `ple-io` | `direct`, `ram` | `direct` | Qwen4. The n-gram table is read row by row, or locked in RAM whole. |
| `ple-row-cache`, `ple-inflight` | rows, reads | 1048576, 256 | Qwen4. Its rows kept in RAM (90 bytes each), and reads at once. |

## Prompts

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `prefill-layer-major` | tokens | 32768 | A prompt is read in groups of up to N tokens, each layer by layer, so a layer's experts are read once a group. A group's rows wait in page-locked RAM. Qwen4: `0` reads a chunk at a time. |
| `prefill` | `auto`, `auto:N`, tokens, `0` | `auto` | Qwen4. The tokens of a chunk: as many as fit, at most N. `0` reads prompts in decode windows. |
| `prefill-chunk` | tokens | 512 | Mistral. The same; `0` reads in windows. |
| `short-read` | tokens | 64 | Qwen4. New parts of up to N tokens are read in decode windows. |

## Drafting

The text is the model's own with drafting on or off ([how exactly](../precision/index.md#what-changes-a-reply)).

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `spec` | tokens | 8 for Qwen4 with a drafter; Mistral 0 | The most tokens of a window: the last one and up to N - 1 drafts. `0` turns drafting off. |
| `suffix-draft` | tokens | 3 | Qwen4. When the last N tokens occurred before, what followed them can serve as drafts. `0`: the drafter alone. |
| `mtp-max-t` | tokens | 0 (as `spec`) | Qwen4. A smaller limit for the drafter's own windows. |
| `mtp-window` | positions | 32768 | Qwen4. How far back the drafter looks. `0`: the whole conversation. |

## Checkpoints and parked conversations

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `prompt-cache` | count | 6 | Checkpoints a conversation keeps, to continue from an earlier turn. `0` reads every prompt from its start. |
| `prompt-cache-root` | tokens | 2048 | Also one at the end of a system prompt of at least this length. `0`: never. |
| `prompt-cache-every` | tokens | 16384 | Qwen4. Also one every N new tokens of a long prompt. |
| `checkpoint-pool-mib` | MiB | 4096 | Page-locked RAM all checkpoints share. |
| `turn-token`, `tail-role-token` | token id | the pack's, none | The token that opens a turn; a role whose short last turn stays out of the checkpoint. |
| `conversation-cache-mib` | MiB | 0 (off) | Qwen4. RAM for conversations another one replaced on the card. |
| `conversation-cache-slots` | count | 4 | The most of them. |
| `conversation-cache-min-free-mib` | MiB | 2560 | RAM left free when one is parked. |
| `conversation-cache-min-tokens` | tokens | 0 | Shorter ones are not parked. |
| `conversation-cache-disk-mib` | MiB | 0 (off) | Qwen4. The same on disk, where it outlives the server ([running](../running.md#conversations-on-disk)). |
| `conversation-cache-dir` | directory | the model's cache folder | Where. |

## Vision

| Setting | Where | Values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | entry | `off`, `dynamic`, `cpu`, a GPU number | `off` | Image input. `dynamic` encodes in the engine and is the one for EXL3 packs and Mistral. [Images](../running.md#images) |
| `video-max-tokens` | entry | 64 to 65536 | 8192 | The most image tokens of one video. [Video](../running.md#video) |
| `image-url-host` | server | `HOST` or `HOST:PORT`, repeatable | none | Other machines may name image URLs on this host. [Image sources](image-sources.md) |
| `image-dir` | server | directory, repeatable | none | Other machines may name image files under it. |
| `image-remote-only` | server | switch | off | This machine's requests count as remote too. |

## Control vectors

Qwen4. A GGUF control vector is added to the streams after each layer. A request switches it with `experimental_speed_projection`.

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `control-vector` | file, repeatable | none | A vector at scale 1. |
| `control-vector-scaled` | `FILE:SCALE,...` | none | Vectors with their scales. |
| `control-vector-layer-range` | `FIRST LAST` | all but the first | The layers it applies to. |
| `cvec-mode` | `add`, `project` | `add` | Add the direction, or take it out of the streams. |
| `cvec-dir` | `per-layer`, `single:L` | `per-layer` | Each layer's own direction, or layer L's for all. |

## Options that change the output

Qwen4. All are off. Each one trades accuracy for speed and is named in a warning at the start. What they cost:
[relaxed drafting](../precision/qwen38-flash-next.md#relaxed-drafting), [routing](../precision/quality.md#lossy-routing-flags).

| Setting | Values | What it does |
| --- | --- | --- |
| `relaxed-drafting` | `true` (0.5) or 0 to 1 | A sampled reply keeps a draft that had at least this probability. Greedy replies, grammars, biases and tool calls stay exact. |
| `route-prior` | `true` (0.5) or a number | The router prefers experts in VRAM by this much log probability. |
| `route-tail-skip` | `true` (9) or a rank | Experts ranked behind it count only where the card holds them. |
| `route-skip-uncached` | 0 to 1 | An expert with less weight than this counts only where VRAM or RAM holds it. |
