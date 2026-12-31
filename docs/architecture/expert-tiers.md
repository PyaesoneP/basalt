# Expert tiers

Where the bytes of a routed expert are when a layer needs them. Settings: [configuration](../configuration/index.md#experts-and-memory).

| Tier | Holds | Filled by |
| --- | --- | --- |
| VRAM | slots for experts, in all the memory the weights and caches leave | the ranking at the start, then what windows route |
| RAM copy (`--resident-budget-gib`) | the experts ranked next, in page-locked RAM | the ranking, then a re-rank between requests |
| Application cache (`--direct-cache-gib`) | experts read from the SSD, the least recently used out first | every read that misses |
| Page cache | the operating system's, over the pack | the system, where the application cache is off |
| SSD | every expert | |

A model need not use them all:

| | Flash-Next | Qwen4 A3B | Mistral 5 Nano |
| --- | --- | --- | --- |
| VRAM | yes | yes | yes |
| RAM copy | yes | yes, nearly every expert | works, slower |
| Application cache | yes | not needed | works, slower |
| Page cache | with the application cache off | yes | yes |
| Changes while decoding | swaps (`--adapt-swaps`) | swaps (`--adapt-swaps`) | without a profile, free slots fill |
| Re-rank between requests | with the application cache | with the application cache | no |
| Read-ahead | `--read-ahead gpu` | no | no |

## The ranking

A start places experts from a ranking, the first of these that there is: the file of `--expert-profile-save` when an earlier run
wrote it, the file of `--expert-profile`, or for the Qwen4 family `data/profiles/<arch>-<layers>x<experts>.prof` beside the
engine. Without one the slots start empty in every layer alike, and there is no RAM copy.

## VRAM

The tier is what the caches leave of the card. When a conversation grows, the caches take memory from the tier's last slots, and
the experts in them move to RAM or are dropped. When a shorter conversation follows, the slots come back with experts in them
(`act/cache_room.hpp`, `act/expert_tiers.hpp`). A long prompt and an image borrow slots in the same way and return them.

**Swaps** (`--adapt-swaps`): windows count what they route. A round exchanges the experts used most among those without a slot
for the ones used least among those with one (`calc/swaps.hpp`). The copies run beside the windows and the tables change between
two of them. Rounds go by windows, never by the clock.

## RAM copy

Page-locked, so the card can read it in place. In each layer the CPU pool takes some of the experts and the card copies the
others over PCIe, as many as make both finish together (`stage_share`).

**Re-rank:** with the application cache on, before each request the copy takes in the experts the last requests routed most and
the cache holds whole, in place of its coldest ones: 1 GiB at most, and nothing is read from the SSD.

## Application cache

One block of RAM with slots by blob size. Reads go around the operating system's file cache, a layer's side by side, each split
into parts. A long prompt borrows a segment of the block for its rows.

It wins where an expert is large and read whole. For Mistral 5 Nano the page cache is faster ([measured](../models/mistral5.md#experts)),
because it keeps the parts of an expert that were read and loses only pages.

## Read-ahead

`--read-ahead gpu`, for Flash-Next with the application cache. In the middle of a window the card waits while the CPU computes a
layer. In that time it runs the next layers once more on rows of its own, with each feed-forward part reduced to its shared
expert, up to the router two layers on. The experts that router clearly chooses are read from the SSD into the cache: those that
score at least 0.1 above a row's last chosen one, 32 at most, and none that the card holds.

A guess that comes true saves the wait. One that does not costs a read and ages out. The replies are the same either way,
because the layer itself still decides which experts it uses.

## Rounding

The CPU and the card round an expert's product differently in the last bits. So where an expert is computed can change a
token that was nearly a tie, and replies can differ between two runs whose experts are placed differently. To compare two runs, pin
the placement: `--adapt-swaps 0`, the same profile, no `--expert-profile-save`, and a fixed `--expert-cache`.

## Code

| Part | File |
| --- | --- |
| The tiers in VRAM and RAM, and the tables on the card | `src/next/act/expert_tiers.hpp` |
| Which slots there are, what a resize and a swap do | `src/next/calc/vram_tier.hpp`, `src/next/calc/swaps.hpp` |
| Who computes which expert | `src/next/calc/expert_split.hpp` |
| The CPU's products | `src/next/act/cpu_experts.hpp` |
| Copies from RAM and the SSD to the card | `src/next/act/blob_copier.hpp`, `src/next/act/expert_stream.hpp` |
| Where an expert's bytes are, the RAM copy, the application cache, the reader threads | `include/basalt/core/file_expert_source.hpp` and the parts it owns |
| The plans of those parts | `core/expert_read_plan.hpp`, `core/expert_tier_plans.hpp`, `core/read_ahead.hpp` |
| The guess at a later layer | `src/models/qwen4exp/next/calc/ahead.hpp` |

Tests: `expert_split_test`, `vram_tier_test`, `expert_read_plan_test`, `file_expert_source_test`, `ram_rerank_test`, `read_ahead_test`.
