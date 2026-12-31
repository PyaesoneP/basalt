# Precision and quality

- [How quality is measured](quality.md): the suite in short, wikitext KLD, and the options that change the output.
- [Quality suite](quality-suite.md): the method in full, and how to build a reference.
- [Flash-Next](qwen38-flash-next.md): where it rounds and what that costs. Qwen4 A3B runs the same code.
- Scores: [Flash-Next](qwen38-flash-next.md#scores), [Qwen4 A3B](../models/qwen4-35b-a3b.md#quality), [Mistral 5
  Nano](../models/mistral5.md#quality).

## What is exact and what rounds

A pack's weights are used as stored. Only the hyper-connections of the Qwen4 family have 8-bit copies. The options that give up
accuracy are off. What remains is rounding: the products' activations are 8-bit in most places, the attention rows are stored in the form `--kv` names,
and the CPU and the card add up an expert's product in a different order.

## What changes a reply

The same prompt at temperature 0 gives the same reply as long as each expert is computed in the same place. It can differ between two
runs when

- the experts are placed differently: another profile, swaps, another amount of free VRAM at the start, or a conversation of another
  length on the card;
- the application cache's re-rank has moved experts into or out of the RAM copy, some of which the card computes;
- the prompt is cut into other chunks.

The difference is in the last bits and shows where two tokens were nearly equal. It does not make a reply better or worse: the
[quality suite](quality-suite.md) scores both the same within its error.

Drafting does not change which token the model chooses, since each draft is checked against the model's own row. A sampled reply
draws by window, so with a fixed seed another `--spec` can give another reply from the same distribution.

To make two runs comparable: `--adapt-swaps 0`, one `--expert-profile`, no `--expert-profile-save`, and a fixed `--expert-cache`.
