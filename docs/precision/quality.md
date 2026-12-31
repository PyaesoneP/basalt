# How quality is measured

Basalt scores a model against a stored full-precision reference, through the decode path that generates tokens.

## The quality suite

Quality is measured with the [quality suite](quality-suite.md): stored BF16 top-K log-probabilities on chat conversations the BF16
model wrote itself, scored through the engine's teacher-forced serve path (or llama.cpp for a GGUF). It reports mean KLD with
percentiles, top-1 agreement, the change in the top token's probability and the PPL ratio, each with a conversation-bootstrap
error bar, and compares two builds on the same rows in a paired mode.

Numerics changes: report these next to the previous build's, with the paired error bar. Bitwise-neutral changes: show
[greedy identity](#greedy-identity).

## Lossy routing flags

Three options of the Qwen4 family trade accuracy for fewer experts that the card does not hold. They are off. The start names each one in
a warning, the server reports them, and `basalt-bench` marks the run LOSSY. They apply to decode windows, not to prompts or the
drafter.

- **`--route-prior [LAMBDA]`** (alone: 0.5): a window chooses its experts as if those in VRAM had LAMBDA more log probability. The
  chosen experts keep the router's own weights.
- **`--route-tail-skip [R]`** (alone: 9): of a row's experts, those behind the first R count only where the card holds them. The others'
  weights stay as they were.
- **`--route-skip-uncached W`**: an expert with a weight below W in every row of the window counts only where VRAM or RAM holds it,
  so it is never read from the SSD.

With them the routing follows the placement and the placement follows the history, so the same prompt can give different text on
different runs.

What `--route-skip-uncached` does to Flash-Next's EXL3 pack (40 wikitext chunks; a replayed agent conversation of 35K to 40K tokens
on the [reference machine](../platforms.md), whose power limit was not recorded):

| W | KLD | Read from the SSD a token | Decode |
| --- | --- | --- | --- |
| off | 0.0496 | 144 MB | 8.5 to 9.5 tok/s |
| 0.04 | 0.0500 | 145 MB | 8.2 tok/s |
| 0.06 | 0.0543 | 121 MB | 9.7 tok/s |
| 0.08 | 0.0680 | 66 MB | 13.8 tok/s |

## Greedy identity

A change that should not move a bit is checked token by token: `tools/greedy_identity.py OLD NEW --model PACK --logits`
([building](../building.md#comparing-two-builds)). Pin the placement first.

## Wikitext KLD

A quick check on wikitext-2 against a llama.cpp KL-divergence base. The [quality suite](quality-suite.md) is the measure that counts.

### The gate

```sh
bin/basalt-bench --engine bin/basalt-next --model PACK.basalt --kld 100 --kld-base BASE.kld -- --kv int8
```

`tools/ppl_gate.py` does the same from Python and compares two runs' rows (`--diff A/rows.tsv B/rows.tsv`).

- **Text:** wikitext-2 in 512-token chunks. The first 256 tokens of each chunk are prefilled.
- **Scored rows:** 256 to 510, through the decode path in verify windows of `--kld-t` tokens (default 3). The window tokens are the
  reference text, so the drafter's output is not used.
- **Reference:** a llama.cpp KL-divergence base file (`--kl-divergence-base`).
- **KLD** is KL(base || test) over the full vocabulary, from the fp32 log-softmax, summed in double. Base terms at log-probability -16 or
  below are skipped, a tiny underestimate.
- **Reported:** PPL, mean KLD (the tables also give median and p99) and top-1 agreement.
- **Length:** 20 chunks for a quick check. A change to numerics needs 100.
- **Determinism:** two runs of one build match row for row when the experts are pinned.

### The BF16 reference

Every score is against the original model in BF16:

| Model | Base | Base PPL |
| --- | --- | --- |
| Qwen3.8-Flash-Next | unsloth's BF16 GGUF through `llama-perplexity` (llama.cpp commit 436f6f89e), 100 chunks of 512, `-b 8192 -ub 8192` | 3.2749 (3.2733 on the scored rows) |

The bases are published as the [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) dataset on Hugging Face,
with checksums: pass one to `basalt-bench --kld --kld-base FILE` to score a build or a pack.

A quantized base is not a reference: llama.cpp's Q8_0 GGUF adds its own rounding, and every pack reads 0.003 to 0.010 higher
against it.

### Reproduce the reference

Flash-Next base (the model does not fit in RAM and VRAM, so the experts stream from disk):

```sh
llama-perplexity -m Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base flashnext-bf16-base.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99 --n-cpu-moe 99 -t 16
```

Score a pack against it with the same command and `-m PACK.gguf --kl-divergence` added.
