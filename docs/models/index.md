# Models

A model is one `.basalt` file. The server reads from it which model it is, how its prompts and tool calls are written, and its
default sampling. Guides: [Qwen3.8-Flash-Next](qwen38-flash-next.md), [Qwen4-35B-A3B](qwen4-35b-a3b.md), [Mistral 5
Nano](mistral5.md). Flash-Next and Qwen4 A3B are one model family at two sizes and share their code and options.

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| --- | --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4exp` | `mistral5` |
| Pack | EXL3 as turboderp's checkpoint stores it | NVFP4 experts | MXFP4 experts and BF16 weights, as released |
| Layers | 48 | 40 | 44 blocks, 28 with experts |
| Experts | 512 a layer, 10 a token | 256 a layer, 8 a token | 512 a layer, 10 a token |
| Trained context | 262,144; further with `--rope-scaling yarn` | 1,048,576 | 1,048,576 |
| Drafting | on, `--spec` 8 | on, `--spec` 8 | off, `--spec` 2 to 4 turns it on |
| Attention caches (`--kv`) | fp16, int8, k8v4, q4_0, nvfp4 | the same | fp8, int8 |
| Requests at once | up to 8 | up to 8 | 1 |
| Parked conversations | in RAM and on disk | the same | no |
| Images | `dynamic` | `dynamic`, a GPU number or `cpu` | `dynamic` |
| Video | yes | yes | no |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`) | the same | `low`, `high`, `max` (`none` = `low`, `medium` = `high`) |
| Tool calls | `<tool_call>` | `<tool_call>` | `[TOOL_CALLS]` |
| Sleep, lending VRAM | yes | yes | yes |

## What each one needs of a machine

| | Flash-Next | Qwen4 A3B | Mistral 5 Nano |
| --- | --- | --- | --- |
| Pack on the SSD | 115.3 GiB | 43.0 GiB | 57.6 GiB |
| Its experts | 57.6 GiB | 16.9 GiB | 46.2 GiB |
| Of them in 12 GB of VRAM | 7 to 8% | 31% | 7% |
| Decode waits for | the SSD | the CPU | the page cache and the SSD |

The more RAM, the less the SSD is read.
