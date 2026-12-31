# Adding a model

A model of this project is mixture-of-experts and has kernels of its own. Its engine code goes in `src/models/<model>/next/`, its
kernels in `src/models/<model>/` and `include/basalt/models/<model>/`. Shared code never names it
(`tools/check_model_layering.sh`). Mistral 5 Nano (`src/models/mistral5/next/`) is the smaller example to read.

## The engine side

| Folder | Files | What they do |
| --- | --- | --- |
| `data/` | `spec`, `settings`, `weights`, `buffers`, `plan` | the pack's description, the checked options, where every tensor and buffer is |
| `calc/` | `spec` | metadata to description |
| | `settings` | the model's own options, and options to settings or a refusal |
| | `weights`, `memory` | the layout of tensors and buffers, and the reads that fill them |
| | `window` or `forward`, `read` | the programs of a decode window, a commit, and a layer of a prompt |
| `act/` | `model`, `experts`, `reader`, `session` | the start, the experts' tiers, a prompt's read, and the `Engine` the shared code calls |
| | `entry` | the model's traits and `open()` |

`entry.cpp` returns a `ModelEntry` (`src/next/act/engine.hpp`): how to open the model, and its `ModelTraits`
(`src/next/data/traits.hpp`), which hold what the shared code needs to know about its text: end tokens, the token that opens a turn, the form of a
tool call and of thinking, the pre-tokenizer, the most slots, its own options, and what the quality gate starts it with.

Reuse what is there before writing anything: the VRAM and RAM tiers, the caches that follow the conversation, the split between
CPU and card, the readers, checkpoints, slots, sampling and grammar are shared, and take a model's numbers as arguments.

A running state that only moves forward (a recurrence, a convolution's history) has to be part of `save_state`, `load_state` and
the start of a conversation at position 0. A forgotten one breaks only the second conversation, which a single test prompt
does not show.

## The server side

One file in `serve/models/`: a `Dialect` (`serve/models/__init__.py`) with the prompt's rendering, the parser of the streamed reply,
the stop texts and what closes the thinking. `dialect_for` maps the architecture id to it.

## The build

Add the id to `BASALT_BUILTIN_MODELS` in `cmake/models.cmake`. The model's libraries are in `src/models/<model>/<model>.cmake` and its
tests in `tests/models/<model>/tests.cmake`. Both are included only when the model is built. `basalt-next` takes every built model
that has a `next/act/entry.cpp`.

## Before it is done

- The converter writes its pack (`tools/convert/`, [model file](../model-file.md)).
- Each kernel has a parity test and a line in a microbenchmark.
- Each calculation has a CPU test.
- The [quality suite](../precision/quality-suite.md) has scored it against a reference, and its page in `docs/models/` says how.
- `basalt-bench` runs on it. Its prompts may need token ids of their own in `data/bench/<model>`.

## Another width of the Qwen4 family

Flash-Next and Qwen4 A3B are one model, `qwen4exp`, at two widths. The engine reads the widths from the pack. A kernel compiled for a
fixed width has one copy for each: a `<name>_body.inc` included once per shape of
`include/basalt/models/qwen4exp/shape.hpp`. A new width is a row there and a copy in each such kernel, and a `static_assert` fails where one is
missing. The formats a pack stores choose its kernels, not its width.
