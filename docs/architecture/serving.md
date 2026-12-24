# Persistent serving

`Runtime` (`state.hpp`) holds what every model shares: the input, the conversation chain, the slots. `Request`
(`request.hpp`) runs one request's phases in order. A model answers through their virtual calls, which run per request,
per command or per batch window; `Request::decode_loop` (`decode_loop.hpp`) is instantiated once per model, so a window
pays no indirect call. `Flow::next` returns to command dispatch; `Flow::error` ends serving; `Flow::quit` runs shutdown.

| Concern | Implementation |
| --- | --- |
| Lifecycle and shutdown | `runtime.cpp` |
| Command dispatch and scheduling | `commands.cpp` |
| Input framing, tokenization and watchdog | `protocol.cpp` |
| Request order | `request.cpp` |
| Request keys, token ids and grammar | `request_parse.cpp` |
| Prompt limits | `request_image.cpp` |
| Which source holds the prompt's start, and the model's own pieces for the same bytes | `request_restore.cpp`, `prefix_anchor.hpp` |
| Prompts held by handle and what each slot holds of them | `prompt_handles.cpp` |
| Sampling setup, turn and root parts | `request_prefill.cpp` |
| The window's order | `decode_loop.hpp`, `reply_rows.hpp` |
| The batch slots' rounds: windows, shared rows, groups, accept, drafts | `batch_round.cpp`, `batch_plan.hpp` |
| Completion, slot admission and reports | `request_finish.cpp` |
| The console's figures once the server sends `STATS` (XSLOT, XMAP, INFO cards=) | `console_stats.hpp`, `commands.cpp` |

A model with its own serving derives from both classes in its own folder: `src/models/qwen4exp/serve/` and
`src/models/mistral5/serve/`.

The protocol text and error paths are shared contracts with the Python server and the benchmark client. A structural
change preserves those contracts and is checked against a frozen engine with fixed expert placement, including batch
slots, cancellation and conversation restoration.

## The Python server

`serve/` speaks HTTP and drives one engine process per loaded model over its stdin and stdout. Each module keeps one job, and the
decisions are calculations (pure functions over plain data, with unit tests) beside the actions that apply them: the engine, the
lock, the sockets.

| Concern | Module |
| --- | --- |
| Start-up, the config file and the engine flag checks | `server.py`, `config.py` |
| Models by name, one loaded at a time, parking | `router.py`, `parking.py` |
| HTTP plumbing (reads, chunked bodies, CORS, the key, the SSE and JSON writers) and the route tables | `handler.py` |
| The model routes (chat completions, responses, messages, completions, token counts) | `routes/chat.py` |
| The server's own routes (pages, status, metrics, logs, the control posts) | `routes/pages.py` |
| API request and reply shapes | `api/` |
| One model's engine behind a lock: load, sleep, a request's turn, the figures | `service.py` |
| A turn's calculations (stop cuts, the done result, the closing line, the timings) | `turn_events.py` |
| The stats' calculations (rates, slot counts, best requests, `/v1/status`'s machine block) | `service_stats.py` |
| The engine process: start, requests, batch slots, sleep | `engine/process.py`, `engine/lifeline.py`, `engine/suspend.py` |
| The engine's output lines, and the request protocol's calculations | `engine/lines.py`, `engine/protocol.py` |
| Slot admission and the slot pick | `engine/slots.py` |
| The Qwen and Mistral 5 dialects: prompt format, tool calls, thinking | `models/qwen.py`, `models/mistral5.py` |
