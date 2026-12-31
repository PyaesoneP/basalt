# Example configurations

Start with `bin/basalt-next serve --config basalt_config.json`. Every setting: [configuration](index.md).

## All three models on a 12 GB card and 32 GB of RAM

One model is loaded at a time. [`basalt_config.example.json`](../../basalt_config.example.json) is this file with sampling
defaults.

```json
{
  "version": 2,
  "models": [
    { "alias": "Flash-Next", "model": "models/flash-next.basalt", "max-context": 262144, "kv": "int8", "kv-resident": 1,
      "spec": 2, "adapt-swaps": 0, "resident-budget-gib": 7.5, "direct-cache-gib": 8, "read-ahead": "gpu",
      "prefill-layer-major": 65536, "vision": "dynamic", "expert-profile-save": "models/flash-next.prof" },
    { "alias": "Qwen4-A3B", "model": "models/qwen4-a3b-nvfp4.basalt", "max-context": 262144, "kv": "nvfp4",
      "kv-resident": 32768, "vision": "dynamic", "expert-profile-save": "models/qwen4-a3b.prof" },
    { "alias": "Mistral", "model": "models/mistral5-nano.basalt", "max-context": 1048576, "kv": "fp8", "kv-resident": 1,
      "spec": 4, "prefill-layer-major": 65536, "vision": "dynamic", "expert-profile": "data/profiles/mistral5-29x512.prof",
      "expert-profile-save": "models/mistral5.prof" }
  ],
  "engine": { "ram-reserve-mib": 512, "fit-max-tokens": true },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Why these:

- **Flash-Next** has the largest experts, and most stay on the SSD. The RAM copy and the application cache take 15.5 GiB and leave
  the rest for K/V at the longest context. With its K/V in RAM the card holds experts.
- **Qwen4 A3B** fits in VRAM and RAM, so it needs no cache for the SSD. The RAM copy takes what fits.
- **Mistral 5 Nano** has no RAM budget at all: the system's page cache serves its experts faster.
- **The profiles** say which experts start in VRAM and RAM. From the second start on, each model places from what it learned.
- `ram-reserve-mib` 512 suits a machine that does little else. Leave it out on a desktop in daily use.

## Less RAM in use

Lower `resident-budget-gib` and `direct-cache-gib` first: they are page-locked or held, and nothing else can use them. Without
`direct-cache-gib` the experts on the SSD go through the page cache, which gives way to other programs.

## A card in use by a desktop

Raise `vram-reserve-mib` (default 700) until the start log no longer warns about free VRAM. The model gives up expert slots for it.

## Two requests at once

`"parallel": 2` in a Qwen4 entry. Each waiting conversation keeps a copy of its caches in RAM ([batch
slots](../architecture/batching.md)).

## Free the card when idle

`"idle-sleep": 300` in an entry gives the VRAM back after five minutes, and the next request takes a few seconds longer. With several
models, `"model-cache-mib"` in `server` keeps the ones switched away from in RAM ([parking](models.md#parking-models-in-ram)).
