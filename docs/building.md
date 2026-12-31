# Building and testing

The build commands are in the [README](../README.md#quick-start). The build fetches nothing.

| Program in `bin/` | What it is |
| --- | --- |
| `basalt-next` | the engine; `basalt-next serve` starts the server with it |
| `basalt-bench` | speed and quality measurements ([diagnostics](configuration/diagnostics.md)) |
| `basalt-vision` | the image encoder as a program of its own |
| `basalt`, `basalt-probe` | [the older engine](#the-older-engine) and its tuning tool |

| Folder | Holds |
| --- | --- |
| `src/next`, `src/models/<model>/next` | the engine ([architecture](architecture/index.md)) |
| `src/kernels`, `src/core`, `src/platform`, `include/` | kernels, files and tiers, the operating system |
| `serve/` | the Python server and the web page |
| `tools/` | the converter, the quality suite, checks and comparisons |
| `tests/`, `data/` | tests; expert profiles and the bench's prompts |

## Options

- `-DBASALT_MODELS=all`, or a list of `qwen4exp` (Flash-Next and Qwen4 A3B) and `mistral5`. Required. A model that is left out is not
  compiled, and its packs are refused at the start. The build folder remembers the value. `mistral5` alone does not configure: build it with
  `"qwen4exp;mistral5"`.
- `-DWERROR=ON` makes the project's warnings errors, as CI does.
- `-DBUILD_TESTING=ON` builds the tests.

A compile of the kernels takes several GB of RAM a job. With 32 GB use `-j 8`, and do not build while a model is loaded.

## Tests

| What | How |
| --- | --- |
| Without a card | `ctest --test-dir build -L cpu` |
| With one | `ctest --test-dir build -L gpu`, with no model loaded |
| Server and tools | `pip install -r requirements-test.txt`, then `python -m unittest discover -s serve/tests -t .` and `python -m unittest discover -s tools -t . -p "test_*.py"` |
| The repository's rules | `tools/check_*.sh`, `python tools/check_layers.py` |

`-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ folder>` adds a comparison of the tokenizer with the reference.

## Comparing two builds

- **Same replies:** `python tools/greedy_identity.py OLD NEW --model PACK -- --expert-cache N` runs the bench's prompts greedily on both and
  compares every token, with `--logits` every logit. Pin the experts, since their placement changes the rounding.
- **Same speed:** alternate the two builds in one session, A B B A. The drive's state and the CPU's clocks drift more
  between sessions than most changes are worth ([hygiene](../CONTRIBUTING.md#what-every-change-must-include)).
- **Same quality:** the paired mode of the [quality suite](precision/quality-suite.md#paired-ab).

## The older engine

`bin/basalt` is the engine `basalt-next` replaces. It is still built, serves the same models over the same protocol, and runs under the
same server: name it with `engine-bin` in a model entry, or start with `bin/basalt serve`.

- It has options `basalt-next` does not: `bin/basalt --help` lists them. The server's `kv-pool` setting is for it alone. `basalt-next` takes
  no option it does not know, so a config written for the older engine may have to lose a few.
- It alone starts packs that name themselves `qwen4moe` (Qwen4 A3B in FP8).
- `bin/basalt-probe --model PACK` measures the machine and suggests values for its options.

The documentation describes `basalt-next`.
