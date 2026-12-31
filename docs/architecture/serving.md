# Serving

A request passes two programs: the Python server, which speaks HTTP and routes, and the engine, which does everything that needs the
model. They talk over the engine's stdin and stdout, a line a command and a line an event.

## The engine

`basalt-next --serve` answers commands until `QUIT`. One thread runs them, another reads the input so that a `STOP` reaches a
request that is running.

A request goes through these steps. The first file named decides, the second acts:

| Step | Code (`src/next/`) |
| --- | --- |
| The line is read: sampling, stop rules, grammar, pictures | `calc/request.hpp`, `act/jobs.hpp` |
| The text becomes tokens | `act/texts.hpp` |
| What of the prompt is held already: the live conversation, a checkpoint, a parked one | `calc/prompt.hpp`, `act/checkpoints.hpp`, `act/parking.hpp` |
| The caches get memory for the rest | `calc/conversation.hpp`, `act/cache_room.hpp` |
| The rest of the prompt is read, and checkpoints are saved on the way | `calc/read_plan.hpp`, the model's `act/reader.hpp` |
| The reply is written window by window: drafts, draws, grammar, stop texts | `calc/reply.hpp`, `act/writer.hpp`, `act/drafting.hpp` |
| The request's figures are reported | `calc/report.hpp` |
| Between requests: the RAM copy's re-rank, the profile's save, parked conversations to disk | `act/serve.cpp` |

A model comes in through `Engine` (`act/engine.hpp`): fit the memory, read rows, run a window, draw, save and load the running
state. Every call names the position it works at, so nothing depends on what was called before.

**Resuming.** The caches keep every row a conversation wrote. The running state of the recurrent layers changes with each row, so it is
saved at chosen positions in page-locked RAM. A new prompt continues from the last checkpoint its tokens agree with. When another
conversation takes the card, the whole one can be parked in RAM or on disk (`--conversation-cache-mib`,
`--conversation-cache-disk-mib`).

**Commands:** `GEN` and `GENI` (a request, with pictures), `BGEN` and `BSTOP` for [slots](batching.md), `STOP`, `ENC` (encode
pictures), `VRAM`, `SLEEP`, `WAKE`, `STATS`, `QUIT`. The Python side of the protocol is described at the top of
`serve/engine/process.py`. Both sides, `basalt-bench` and the tools depend on it, so a change to a line is a change to all of them.

## The Python server

`serve/` runs one engine process per loaded model. Its modules also separate calculations from actions.

| Concern | Module |
| --- | --- |
| Start, the config file, the check of engine options | `server.py`, `config.py`, `engine/flags.py` |
| Models by name, one loaded at a time, parked models | `router.py`, `parking.py` |
| HTTP: bodies, CORS, the key, event streams, the route tables | `handler.py`, `security.py` |
| The model routes (chat completions, responses, messages, completions, token counts) | `routes/chat.py` |
| Pages, status, metrics, logs and control | `routes/pages.py`, `monitor.py`, `prometheus.py` |
| The shapes of requests and replies of each API | `api/` |
| One model behind a lock: load, sleep, a request's turn | `service.py`, `turn.py`, `reply.py` |
| What a turn's events mean, what the figures add up to | `turn_events.py`, `service_stats.py` |
| The engine process | `engine/process.py`, `engine/lifeline.py`, `engine/suspend.py` |
| A request alone, and one in a slot | `engine/solo.py`, `engine/batched.py`, `engine/slots.py` |
| The protocol's lines | `engine/lines.py`, `engine/protocol.py` |
| Images, documents and where they may come from | `engine/vision.py`, `engine/image_source.py`, `api/documents.py` |
| How a model writes prompts, tool calls and thinking | `models/qwen.py`, `models/mistral5.py` |

The server parses, routes and streams. It names no model outside `models/`, does not tokenize for the engine and never repairs a
model's output: a grammar in the engine holds tool calls and JSON to their shape.
