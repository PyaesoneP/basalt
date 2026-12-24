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

Flash-Next and Qwen4-35B-A3B on a laptop card, where most experts stay on the drive.
The application cache (`direct-cache-gib`) holds the experts
read from the SSD, the RAM copy (`resident-budget-gib`) the hottest ones, and Flash-Next reads ahead from an approximate pass and
reads long prompts layer by layer. The two RAM budgets and the reserve have to fit the RAM together.

```json
{
  "version": 2,
  "models": [
    { "alias": "Flash-Next", "model": "models/Qwen3.8-FN-EXL3-4.18bpw.basalt", "gpu": "0", "max-context": 131072, "kv": "int8",
      "spec": 2, "resident-budget-gib": 8, "direct-cache-gib": 8, "read-ahead": "gpu", "prefill-layer-major": 65536,
      "prefill-cpu-share": 0, "vision": "dynamic" },
    { "alias": "A3B", "model": "models/Qwen4-35B-A3B-FP8.basalt", "gpu": "0", "max-context": 262144, "kv": "int8",
      "spec": 2, "resident-budget-gib": 12, "direct-cache-gib": 4, "prefill-cpu-share": 0, "vision": "dynamic" }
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
