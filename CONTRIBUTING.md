# Contributing to Basalt

Basalt is a local inference engine for NVIDIA Blackwell GPUs. Every rule below exists to keep its models fast and correct on that one target.

## Scope

- **One GPU, CUDA on Blackwell (sm_120) only.** No ROCm/HIP, no AMD, no Intel/SYCL/oneAPI, no Apple/Metal, no CPU-only main path (a CPU fallback is fine where the GPU path is the default, like the experts held in RAM or `--vision cpu`), and no older NVIDIA architectures (Hopper sm_90 and earlier). No compatibility layers or `#if` branches for them. Pull requests adding another backend or architecture will be closed.
- **Linux x86-64 only.** No Windows, macOS or Arm builds, and no branches for them.
- **OS calls stay in the platform layer.** No raw OS calls outside `src/platform`; a missing seam is added there. See [platform code](docs/architecture/platform-code.md).
- **The models it carries.** The engine carries Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano; another model is added the way [adding a model](docs/architecture/adding-a-model.md) describes.
- **Engine log lines carry their level.** A line to stderr goes through `include/basalt/log.hpp` (`basalt::log::info`, `warn` or `error`), which writes `basalt <area>: [warning: |error: ]<text>`; the server and the terminal read the level from that marker and never from the words. A warning is a fallback or a lost function, an error is a failure or a refusal, everything else is info. `tools/check_stderr_logging.sh` fails when engine code names stderr anywhere else. Lines are terse facts (what was decided, its value, at most the flag to change it), and the text of lines the server parses does not change.
- **No run scripts are shipped.** Running, serving, benchmarking and converting go through Basalt's own executables, never a shell wrapper. Repository checks under `tools/` may be scripts.
- **One fast path.** No per-user tuning flags or alternative kernels selected at run time. A change that wins replaces the old path; a change that doesn't win isn't merged. A/B and diagnostic flags are off by default and are not documented as settings. User-facing settings are limited to model, context and serving options.
- **No shims and no dead code.** A removed or renamed flag, option, field or code path is simply gone: no alias, no fallback, no "was retired" message. The normal unknown-flag error covers it. Code nothing uses is deleted in its own commit.
- **Defaults are measured.** A default, or an automatic pick that replaces one, changes only after a measured run on hardware where it is picked.
- **No environment-variable knobs.** Everything the engine reads is a command-line flag or a config entry; diagnostics (profiling, timing, logs) are flags too, off by default.
- **Decode comes first.** A prefill gain never costs decode speed; every prefill change shows a decode number too.

## Code structure

- **Shared code is model-agnostic.** It sees a model only through the session the model hands it, a model's own code stays in `src/models/<model>`, and a change for one model leaves the others' output and speed as they were. See [adding a model](docs/architecture/adding-a-model.md).
- **Logic exists once.** What two models need lives in shared code and takes each model's numbers as parameters. Follow the existing pattern before adding a new one.
- **One serving loop** runs every request of every model; a model plugs into it and never forks it. See [serving](docs/architecture/serving.md).
- **The engine does the work, the server serves.** Tokenizing and per-request work run in C++. `serve/` parses, routes and streams, names no model, and never repairs model output; constrained decoding (grammar) handles structure.
- **Decisions are calculations.** A choice (what to place, stage, split or evict) is a pure function over plain data with a CPU test. The code that allocates, copies, locks or logs applies the result: plan, then apply.
- **No hidden inputs or outputs.** A calculation reads its arguments and returns its result. A call takes what it needs as arguments, not from a setter called earlier.
- **Calls go one way.** A facade calls its components and they call the platform layer, never back up. Each has the smallest interface that works. In `basalt-next` (`src/next`, `src/models/<model>/next`) the layers are folders ([architecture](docs/architecture/index.md)): `act/` calls `calc/`, and both read `data/` (`tools/check_layers.py` fails on a call the other way, and on a device, thread, file, clock or log in `calc/` or `data/`).
- **Functions stay short.** No function in the layers of `basalt-next` is longer than 60 lines; a longer one is split by what it decides and what it does.
- **Threads are listed.** A component's header names every thread that touches it and the lock, queue or event guarding each shared field.
- **Build structure: no slow TU.** A clean Release build must finish in under 10 minutes on 32 threads, and nvcc compiles a translation unit on one core, so the build takes as long as its slowest `.cu`. Keep every `.cu` to about a minute or two alone: a kernel that is instantiated in several variants (like `dm_moe_kernel`) gets one `.cu` per variant, behind a getter that returns its address (no relocatable device code), and shared device code goes in a header with no kernel in it. A `.cu` does not include another `.cu` (`tools/check_cu_includes.sh` fails on a new one; `tools/cu_includes.allow` lists the few that must inline). Time a new or changed `.cu` alone (`nvcc --time`) and report it with the change.

## What every change must include

1. **A parity test** for every new or changed kernel: random inputs plus the real model geometry, compared against (a) the current Basalt kernel it replaces and (b) the plain CPU reference for that operation (dequantize, then accumulate in double precision). Report the max absolute and relative error against both. A kernel meant to be bitwise-neutral must match the frozen output hashes of the current kernels. The output for a token must not depend on the batch/window width or the token's position in it; the test must check that. Register it with `basalt_test` (`cmake/testing.cmake`) in `tests/tests.cmake`, or in `tests/models/<arch>/tests.cmake` for a model's own kernel.
2. **A profile.** Give a microbench line for the kernel: µs per call and achieved GB/s (or TFLOP/s) against the bytes or FLOPs it must move. Give an end-to-end number from `basalt-bench --engine bin/basalt-next`: ms per decode window and passes/s, not only tok/s, which drafting luck moves.
3. **A quality check:**
   - Bitwise-identical output: show the greedy-identity check against the previous build. Pin the expert tiers, since changes in GPU module size move the auto-sized tiers and change rounding.
   - Changed numerics (new reduction order, precision, quantization): run the [quality suite](docs/precision/quality-suite.md) against the model's BF16 reference through the decode path, in its paired mode against the previous build. Report mean KLD, top-1 agreement and the PPL ratio with their error bars. Large changes need the full set, not just the smoke slice. The `docs/precision/` page that covers the change is updated in the same change, with fresh numbers where it quotes them.
   - The bar: a default path is lossless only when mean KLD and top-1 are the same or better than the previous build's (within the suite's paired error bar). A change that costs quality is opt-in (a flag, as `--kv fp8` is) and its precision page states the measured cost.
4. **Benchmark hygiene:**
   - Every performance number states the GPU power limit it was measured at.
   - A/B comparisons alternate the two builds in the same session (ABBA), with the expert tiers pinned to the same placement in both. Numbers taken in different sessions drift and aren't comparable.
   - Numbers are cold first runs of the real engine, at a placement real users get. A gain that only exists with experts spilled to the SSD is not a headline.
   - A claim that something can't get faster comes with a per-step breakdown against the measured hardware limit.
   - Keep warm-up and fixture order as `basalt-bench` defines them.

## Code style

- Kernels are `__device__` stage functions that take their block/warp index as an argument, with thin `__global__` wrappers, so they can be fused into persistent kernels. Never use `cp.async.bulk.shared::cluster`; use `cp.async.bulk.tensor.*.shared::cta` for TMA.
- Comments are brief and stateless: what the code does and why. No hardware names, measured numbers, dates or history in comments. Those belong in the commit message or the PR.
- Keep adapted third-party code's license headers intact (ggml/llama.cpp is MIT).

## Commits and pull requests

- Small, logical commits with the message style `area: what it does`. Each commit must build. A small change across areas is one commit.
- No personal names or serving configurations in commit messages, comments or docs.
- Ported or adapted work keeps its original authors as `Co-Authored-By` lines.
- Never amend or force-push shared branches; add new commits.
- No notes, scratch files or generated reports in the repo.
- Docs: no file over 300 lines; split a longer topic into a folder of files; keep docs short, stateless and free of duplication. Web UI text uses proper casing ("Basalt") and no em dashes.
- A PR description lists: what changed, the parity results, the microbench and `basalt-bench` before/after (with the power limit), and the quality-check result.

## License

Basalt is MIT licensed and is based on Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors). By contributing you agree your contribution is licensed under the same terms. See `LICENSE` and `THIRD_PARTY_LICENSES`.
