# The GPU

A model runs on one card. `gpu` names it, in a model entry, on the server's command line and for `basalt-bench`.

- The value is one card's number, `"0"`, as `nvidia-smi` numbers them. Where `CUDA_VISIBLE_DEVICES` is set, it counts within
  that list.
- Left out, it is GPU 0. A warning at the start names the other cards.
- The card has to be Blackwell (compute capability 12.0).
- A list, `all`, `auto` or a number past the last card stops the start.

`bin/basalt-next --model PACK --gpu-plan` checks the options and prints the choice as JSON, without loading the model.

The image encoder can run on a second card: give `vision` its number ([images](../running.md#images)).
