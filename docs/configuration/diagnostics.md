# Measuring and debugging

Options for measuring and testing the engine. They are off by default and are not settings.

## Speed: `basalt-bench`

```sh
bin/basalt-bench --engine bin/basalt-next --model PACK.basalt [bench options] [-- ENGINE OPTIONS...]
```

It starts the engine, reads prompts and decodes fixtures from `data/bench`, and prints a table with the power limit. Name the engine:
without `--engine` it takes `bin/basalt-next`.

| Option | Default | What it does |
| --- | --- | --- |
| `-t conv,struct,prose` | | Decodes these fixtures, always in this order |
| `-p DEPTHS` | 16384 | Reads prompts of these lengths, `16k,32k` |
| `-r N` | 1 | Repeats the set. The first round is the cold one |
| `--seed N` | the clock | Makes the sampled fixtures repeat |
| `--set "OPTION VALUE"` | | Replaces or adds an engine option |
| `-o md`, `-o json` | `md` | JSON has every window, clock and option |
| `--logs DIR` | | Keeps the engine's logs |
| `--power-label W` | read from the card | The limit to print, where the driver does not tell |
| `--hardware` | | Measures CPU, RAM and the link, without a model |

A cold first run at the settings people use is the number that counts. How to compare two builds:
[building](../building.md#comparing-two-builds).

## Quality: `basalt-bench`

| Option | Default | What it does |
| --- | --- | --- |
| `--quality FILE` | | The [quality suite](../precision/quality-suite.md) against a stored reference |
| `--smoke` | | A twentieth of it |
| `--quality-top K` | 256 | Ids compared per row |
| `--quality-role R` | `assistant` | The rows to score: `assistant`, `other`, `all` |
| `--quality-max-context N` | 5120 | Leaves out longer conversations |
| `--quality-boot B` | 2000 | Bootstrap resamples of the error bars |
| `--kld [N]`, `--kld-base FILE`, `--kld-t T` | 20 chunks, T 3 | [Wikitext KLD](../precision/quality.md#wikitext-kld) |

## One prompt, no server

```sh
bin/basalt-next --model PACK.basalt --tokens 1,2,3 --max-new 32
```

| Option | Default | What it does |
| --- | --- | --- |
| `--tokens LIST`, `--tokens-file PATH` | | The prompt as token ids |
| `--max-new N` | 16 | Tokens to write |
| `--greedy` | on | The likeliest token each time |
| `--seed S` | | Draws instead, with `--top-k` 20, `--top-p` 0.95 and `--temperature` 1 unless given |
| `--stop-eos`, `--eos-ids LIST` | off, the pack's | Stops at an end token |
| `--gpu-plan` | | Prints the card and the checked options as JSON, and exits |

## What windows did

| Option | What it does |
| --- | --- |
| `--draft-log FILE` | A line for each window: its rows, the drafts kept, whether a repeat made them, its times |
| `--diag-logit-hash` | A hash of each kept row's logits in the log, for `tools/greedy_identity.py --logits` |
| `--ppl-base FILE`, `--ppl-out FILE` | The reference of `ppl=` requests, and where scored rows go |

On `--serve`, a request line may carry `ppl=K` (score chunk K of the base, `ppl_t=T` tokens a window) or `score=N score_top=K` (force the
request's own tokens and write the rows from N on with their K likeliest ids).

## The engine's log

`~/.cache/basalt/<id>/engine.log`. The start names the tiers' sizes, and each request ends with where its experts were computed and
what was read from the SSD. The same figures are in the server's `done` line and on `/metrics`.

`build/basalt-device --list-devices`, `--link-rates` and `--selftest` check the card alone.

## Load on a running server

`tools/serve_soak.py URL topics --streams 4` runs steady streams, and `soak` random traffic with cancels and overlong prompts.
`tools/batch_identity.py` compares prompts answered alone and together.
