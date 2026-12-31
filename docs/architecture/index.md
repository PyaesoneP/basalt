# Architecture

How the engine `basalt-next` is built, for people who change it. The rules behind it are in [contributing](../../CONTRIBUTING.md#code-structure).

- [Expert tiers](expert-tiers.md): VRAM, RAM and the SSD, and what moves between them.
- [Batch slots](batching.md): how several conversations share the card.
- [Serving](serving.md): a request's way through the engine and the Python server.
- [Adding a model](adding-a-model.md).
- [Platform code](platform-code.md): where OS calls may be.

## Data, calculations, actions

Code is one of three things, and each has its own folder:

| Folder | Holds | May use |
| --- | --- | --- |
| `data/` | plain structs: a pack's description, the settings, a memory plan, a program for the card, a request | `data/` |
| `calc/` | functions from data to data: they read their arguments, return a result and touch nothing else | `data/`, `calc/` |
| `act/` | what has an effect: the card, threads, files, the clock, the log | everything below it |

Calls go one way, `act/` to `calc/` to `data/`. `tools/check_layers.py` fails on a call the other way, and on a device, thread, lock,
file, clock, random source or log in `calc/` or `data/`.

The point is that every decision can be tested without a card. Which experts go where, how a prompt is cut, which kernels a
window launches and in what order: each is a value a CPU test can look at.

| Where | What |
| --- | --- |
| `src/next/` | the code every model shares |
| `src/models/<model>/next/` | a model's own, in the same three folders |
| `src/kernels/`, `src/models/<model>/` | the CUDA and CPU kernels, which the layers call |
| `src/core/`, `src/platform/` | files, loading, the RAM tiers, the operating system |

## Work for the card is a list

A window or a layer of a prompt is a `Program` (`src/next/data/program.hpp`): a vector of steps, each a kernel launch with its
arguments, a copy, a fill, or a signal or wait between streams. A calculation returns it, for example `window_program(card,
scratch, rows)`. Every address and number in it is fixed. What changes from one run to the next is data the card reads from
a buffer, so the same program serves every position.

`Device` (`src/next/act/device.hpp`) carries programs out. The first time it launches the steps one by one, the second time it
records them as a CUDA graph, and from then on it replays the graph. A window costs one launch, and no per-token work is
added by building it as data.

## A start

1. The option table (`calc/options.cpp`, and each model's `calc/settings.cpp`) reads the command line. The same table writes
   `--help`, and the server checks a config against it.
2. `calc/spec` reads the pack's metadata into a description of the model.
3. `calc/settings` checks the options against it. A refusal is a sentence that names the option.
4. `calc/weights` and `calc/memory` lay out every tensor and buffer and list the reads that fill them.
5. The loader reads them, the card's first. The caches take their first memory and the rest of the card becomes slots for
   experts.

## A decode window

A window runs the last token and the drafts after it through every layer.

1. The host writes the window's tokens and positions, and starts the program.
2. In each layer the card routes the rows to experts and computes those it holds. For the others it rings a bell in mapped RAM.
3. A thread on the host (`act/bell.hpp`) sees the bell, and the CPU pool computes those experts from RAM or reads them first. Some
   experts of the RAM copy are read by the card over PCIe instead: `split_experts` (`calc/expert_split.hpp`) divides them so that both
   sides finish together. The same function runs on the card and on the host.
4. The card adds the results and goes on to the next layer.
5. After the last layer each row's token is drawn. Drafts that match stay, and the kept rows are committed to the running state.

While the CPU computes, the card can run a [guess at a later layer](expert-tiers.md#read-ahead), and beside the next window it
drafts and commits.

## A prompt

A prompt of a few tokens is read in decode windows. A longer one is cut into groups, a group into chunks (`calc/read_plan.hpp`), and a
group goes through the model one layer at a time: every chunk through layer 1, then every chunk through layer 2. The rows
wait in page-locked RAM between the layers. A layer's experts are then copied to the card once per group.

The chunk buffers and the ring the experts pass through take slots of the VRAM tier for the length of the read, and the slots get
their experts back after it. The running state is saved where a later request may want to continue: at the last turn, at the end
of the system prompt, and every so many tokens.

## Threads

One thread drives the card and the requests. The others are the CPU pool, the bell's thread, readers for the SSD, a thread for
copies into the VRAM tier, the input pipe, the RAM guard and a watchdog. Each header in `act/` names the threads that may call it.
The watchdog ends an engine whose request has not moved for a minute, with a report of where it stood, and the server starts it
again.
