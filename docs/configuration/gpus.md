# The GPU

Basalt runs a model on one GPU. `gpu` names it, in the server (`"gpu"` in a model entry, or `--gpu`), in `basalt` itself, in
`basalt-bench` and in `basalt-probe`.

| Setting | Values | Default |
| --- | --- | --- |
| `gpu` | one card's number (`0`) | GPU 0; one warning at start names the other visible cards |

- Cards are numbered as `nvidia-smi` numbers them. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list.
- The card must be Blackwell (sm_120).
- Naming a card (`gpu 0`) is a choice and prints no warning.
- Anything else, such as a list of cards, `all` or `auto`, is an error before the load, as is a number past the visible cards.

`--gpu-plan` checks a model's flags and prints the choice as JSON, without loading the model.

The image encoder's sidecar can run on another card: `vision` takes a GPU number ([vision](index.md#vision)).
