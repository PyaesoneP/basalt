# AGENTS.md

Basalt is a local inference engine for mixture-of-experts models (Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano), built for NVIDIA Blackwell (sm_120) on Linux x86-64. A model runs on one Blackwell GPU and system RAM holding the experts that do not fit. The engine is `basalt-next`: C++/CUDA in `src/next` and each model's own code in `src/models/<model>/next`, over the kernels and shared parts in the rest of `src/` and in `include/`. The Python server with an OpenAI- and Anthropic-compatible API is in `serve/`. The older engine, `basalt`, is still built. Start with [the architecture](docs/architecture/index.md).

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Data, then calculations, then actions.** Describe a change as plain data, decide it in a pure function in `calc/` with a CPU test, and let `act/` only carry it out. Parsing, choosing, sizing and formatting never live in `act/`. If a function in `act/` needs a test to be trusted, its decision belongs in `calc/`. Run `tools/check_layers.py` before committing.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **No amends, no force-pushes.** Always make new commits.
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**
