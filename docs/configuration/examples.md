# Example configurations

Start with `bin/basalt serve --config basalt_config.json`. Model paths are relative to the file. Settings: [configuration](index.md).

## One GPU (32 GB) and RAM

```json
{
  "version": 2,
  "models": [{ "model": "model.basalt", "gpu": "0", "max-context": 262144, "kv": "int8" }],
  "engine": { "resident-experts": true, "vram-reserve-mib": 700 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A 12 GB card, 32 GB of RAM, experts on the SSD

All three models on a laptop card, where most experts stay on the drive. One is loaded at a time.

- **The Qwen4 models:** the application cache (`direct-cache-gib`) holds the experts read from the SSD, the RAM copy
  (`resident-budget-gib`) the hottest ones. Flash-Next reads ahead from an approximate pass and reads long prompts
  layer by layer. The two RAM budgets and the reserve have to fit the RAM together.
- **Mistral 5 Nano:** no RAM budget, as the page cache serves its experts faster. `kv-resident` keeps the attention's
  rows in RAM, which leaves the card to the experts ([long contexts](../models/mistral5.md#long-contexts)).

```json
{
  "version": 2,
  "models": [
    { "alias": "Flash-Next", "model": "models/Qwen3.8-FN-EXL3-4.18bpw.basalt", "gpu": "0", "max-context": 131072, "kv": "int8",
      "spec": 2, "resident-budget-gib": 8, "direct-cache-gib": 8, "read-ahead": "gpu", "prefill-layer-major": 65536,
      "prefill-cpu-share": 0, "vision": "dynamic" },
    { "alias": "A3B", "model": "models/Qwen4-35B-A3B-FP8.basalt", "gpu": "0", "max-context": 262144, "kv": "int8",
      "spec": 2, "resident-budget-gib": 12, "direct-cache-gib": 4, "prefill-cpu-share": 0, "vision": "dynamic" },
    { "alias": "Mistral", "model": "models/Mistral-5-Nano-Preview.basalt", "gpu": "0", "max-context": 1048576, "kv": "fp8",
      "kv-resident": 1, "spec": 4, "prefill-layer-major": 65536, "vision": "dynamic" }
  ],
  "engine": { "ram-reserve-mib": 512, "fit-max-tokens": true },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A GPU and a smaller second card (peer expert tier)

Like the first, with `"gpu": "0,1"`, `"gpu-mode": "peer"` and `"vision": 1`, which runs the image encoder on the second card too.

## A low-VRAM card

Like the first, with `"max-context": 65536`, `"kv": "q4_0"` and `"vram-reserve-mib": 1024`.

Several models: [models and the router](models.md). `"relaxed-drafting": 0.5` in an entry trades exactness under sampling for speed
([precision](../precision/qwen38-flash-next.md#relaxed-drafting)).
