# Running the server

```sh
bin/basalt-next serve --config basalt_config.json
```

- [Start](#start) · [Memory](#memory) · [Several requests at once](#several-requests-at-once) · [Conversations on
  disk](#conversations-on-disk) · [Sleep and unload](#sleep-and-unload) · [Lending VRAM](#lending-vram)
- [Images](#images) · [Video](#video) · [The log](#the-log) · [The web page](#the-web-page) · [Metrics](#metrics)

Settings: [configuration](configuration/index.md). Several models: [models and the router](configuration/models.md).

## Start

The page is up at once and the model loads behind it. The header shows the progress, and so do `/health` and `/metrics`
(`load.percent`, `load.gib`). Requests wait for the load and get a 503 if it fails. A server whose first load fails ends.

The model picker loads another model, and the Unload button takes the loaded one off the card until the next request.

## Memory

**VRAM.** The weights, the working buffers and the first part of the caches are allocated at the start, `--vram-reserve-mib` stays free,
and all the rest becomes slots for experts.

**The caches follow the conversation.** `--max-context` is a limit and allocates nothing. As a conversation grows, its attention
rows take memory in steps, from the last expert slots, and a shorter conversation gives them back:

| | At least | Step |
| --- | --- | --- |
| Flash-Next, Qwen4 A3B | 32,768 positions | 16,384 |
| Mistral 5 Nano | none | 65,536 |

With `--kv-resident N` only the first N positions' rows are in VRAM. The others are in page-locked RAM and grow and shrink by the
same steps. The card reads them there. The index that picks which rows a sparse layer reads stays in VRAM. A long context in VRAM
costs experts on the card, one in RAM costs page cache: which is better depends on the model, and [its page](models/index.md) says.

**RAM.** `--ram-reserve-mib` (2048) is left free for the rest of the machine.

- The RAM copy of experts keeps the reserve and 2 GiB more free, and 8 GiB when its size is left to the engine. A larger
  `--resident-budget-gib` than there is room for is refused, and the message says what fits.
- The RAM copy and the application cache are not given back while the model runs. The page cache is, whenever another program
  needs RAM.
- While serving, a guard watches the free RAM. Below the reserve the engine drops parked conversations and returns its free heap,
  and a new request waits up to 30 s for RAM to come back. A running request ends with an error only when RAM is nearly
  gone. `--ram-reserve-mib 0` turns the guard off.

## Several requests at once

`--parallel N` serves N requests at once on the Qwen4 family, up to 8. Their replies take turns on the card, and each can use the whole
`--max-context` ([batch slots](architecture/batching.md)). More requests wait in the order they came. Mistral 5 Nano answers one at a
time.

A follow-up finds its conversation by its tokens. A client can also name its session, and then the next turn goes to the slot
that holds it. The session is the first of these headers that is set, else the body's `session_id`: `x-llm-flow-id`,
`x-claude-code-session-id`, `x-session-id`, `x-session-affinity`, `x-grok-conv-id`, `x-grok-session-id`. A client may send one id for a
session and its parallel subagents: each conversation keeps its own slot.

## Conversations on disk

With `--conversation-cache-disk-mib N` (Qwen4 family), conversations of at least 8,192 tokens are written to the model's cache folder: when
another one takes the card, when the server has been idle for a second, before sleep and at the end. After a restart, a prompt that
starts with a stored conversation reads it back instead of computing it.

A file is bound to the pack and to the settings its rows depend on, and checked by hash. The folder keeps to the budget, the least
recently used first, and a write always leaves 4 GiB of the volume free. `--conversation-cache-mib` does the same in RAM.

## Sleep and unload

| Setting | After so many idle seconds | The next request |
| --- | --- | --- |
| `--idle-sleep` | the VRAM is freed, the process keeps its RAM, the experts in it and the conversation | wakes it in seconds |
| `--idle-unload` | the engine ends | loads the model again |

Sleep needs a driver that can suspend a process, and enough RAM for what is left on the card with 8 GiB to spare. Without either
the model stays awake and the log says why. With several models, `--model-cache-mib` puts the ones switched away from to sleep in the
same way ([parking](configuration/models.md#parking-models-in-ram)).

## Lending VRAM

`POST /v1/vram` with `{"reserve_mib": N}` makes the expert slots leave N MiB of the card free, for another program. `null` goes back to
the start's reserve. The answer has the figures after the change.

It needs a moment between requests. While one runs, the answer is `202` with `"status": "pending"`, and requests that arrive
later wait for the change. A later call replaces a waiting one. `GET /v1/status` shows it under `vram`.

## Images

`--vision off | dynamic | cpu | GPU number`:

| Mode | The encoder runs | Takes | For |
| --- | --- | --- | --- |
| `dynamic` | in the engine, on the model's card | some expert slots while it encodes | every model |
| GPU number | beside it, `bin/basalt-vision` on that card | VRAM of that card | Qwen4 family packs with a plain projector |
| `cpu` | beside it, on the CPU | nothing | the same, much slower |

EXL3 packs and Mistral 5 Nano take `dynamic` only. The encoder reads the vision tower from the pack. An image may be 32 MiB and 64
megapixels, and not in a system prompt. Which images a request may name: [image sources](configuration/image-sources.md).

## Video

With images on, the Qwen4 family reads video. A user message names one as it names an image, from the same sources:

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`, or llama.cpp's `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`, or a `url` source |

Frames are taken 2 a second, 4 to 768 of them, evenly spaced. A part may set `fps` (up to 60) and `max_frames`. All frames are scaled
to one size so that the video fits `--video-max-tokens` (8192), and two frames are read as one picture with its time in the
prompt. Sound and rotation are not read: a phone's portrait clip arrives sideways. A video may be 1 GiB.

Decoding needs FFmpeg on the machine ([platforms](platforms.md#ffmpeg-for-video)). The start says `video  on` or `video  off` with the
reason. A second question about the same video starts from the video already read.

## The log

Lines start with `[server]`. A request ends with one line:

```
[server] s1 done  pp=49949/47841c 0.9s 2226t/s  tg=457 87.9t/s acc=70% dl=1.6  ttft=1.0s  end=stop  hit=85.4%  pcie=0.0%
```

| Field | Meaning |
| --- | --- |
| `pp=A/Bc` | the prompt's tokens and how many were held already; time and rate are those of the new ones |
| `tg` | tokens written and their rate |
| `acc`, `dl` | drafts accepted of those offered; tokens a window. Absent without drafting |
| `ttft` | time to the first token |
| `end` | `stop`, `length`, `cancelled`, `disconnect` or `error` |
| `hit`, `pcie` | expert lookups that VRAM served, and that the card read from RAM |

These times are a whole request's, with the gaps between windows. For the time of a window use `basalt-bench`
([diagnostics](configuration/diagnostics.md)).

The engine's own lines go to `~/.cache/basalt/<id>/engine.log`, and the start names the file. Past 10 MiB it moves to `engine.log.1` at
the next start. An engine that dies writes its reason there, and the server quotes it.

## The web page

The server's address shows it. At the top: the rate of the reply and of the prompt, and where the experts are, as a map of 640
experts sampled over all layers (colour: VRAM, RAM or SSD; brightness: used lately). Below, four tabs (keys `1` to `4`):

- **Requests:** the queue, the recent ones, the best since the start, the totals.
- **Slots:** a card for each slot with its request, context and drafting.
- **Hardware:** the card's load, power, temperature, VRAM and PCIe traffic; CPU, RAM, disk reads.
- **Logs:** the console, all of it or warnings only.

## Metrics

- `GET /metrics`: JSON, or Prometheus text when `Accept` asks for `text/plain` or with `?format=prometheus`. Names start with
  `basalt_`. With several models: `?model=NAME`.
- `GET /slots`: each slot's request, with drafts accepted by position and lookups by tier.
- `GET /v1/status`: the model, the context, VRAM.
- `GET /api/state/stream` and `/api/logs/stream` feed the page as event streams, eight clients each.
- `/api/logs` needs the API key where one is set.
