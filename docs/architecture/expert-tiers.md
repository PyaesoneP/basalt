# Expert tiers

Where a routed expert's bytes are when a layer needs them, for engine contributors. Settings: [configuration](../configuration/index.md#expert-cache-and-memory).

| Tier | Holds | Code |
| --- | --- | --- |
| VRAM | the expert cache: the most routed experts, moved by the adaptive tier or kept as placed | `core/expert_cache.hpp` |
| Peer card | experts the main card does not hold (`gpu-mode peer`) | `core/peer_experts.hpp` |
| RAM copy | the experts no GPU holds, hottest first, within `--resident-budget-gib` | `core/resident_copy.hpp` |
| Application cache | experts read from the SSD (`--direct-cache-gib`), least recently used out | `core/expert_slots.hpp` |
| File | the pack's experts section, or an EXL3 checkpoint's shards | `core/expert_file_map.hpp` |

The CPU pool asks an `ExpertSource` (`core/expert_source.hpp`) for each blob it computes. `ArenaExpertSource` reads the whole
experts section into pinned RAM once; it serves a machine whose RAM holds every expert. `FileExpertSource` serves every other
start: the RAM copy and the files behind it.

## `FileExpertSource`

A facade (`core/file_expert_source.hpp`) that owns the components and answers the `ExpertSource` interface from them. Calls go
one way: the facade calls the components, the components call the platform layer. Callers reach the RAM copy's own operations
through `ram()`.

| Component | Job |
| --- | --- |
| `ExpertFileMap` | where each expert's bytes lie: the mapped section, or an EXL3 blob's three role ranges in the checkpoint's files; the geometry |
| `ResidentCopy` | the RAM copy: its plan, pinning, top-up, the places of each expert, and its moves (`resident_moves.cpp`): the adaptive tier's exchanges and spares, the re-rank's takes, the homes a shrinking VRAM cache gives up |
| `StagePool` | blob-sized slots for experts no cache holds; a slot is reused only `kStageAge` (3) layer changes after its blob was last asked for |
| `AppCache` | the application cache: one arena cut into a region per blob size, an LRU list per region, every read unbuffered; its lendable segment goes to a long prompt between prompts |
| `RoleReaders` | the decode batch's reader threads (`kRoleReaders`, 8): a layer's blobs read side by side, demand first, each in `kDirectChunks` (3) chunks |
| `AheadReaders` | the read-ahead's reader threads, in chunks of `kAheadChunk` (512 KiB) |

The decisions are calculations, pure functions over plain data with CPU tests: `core/expert_read_plan.hpp` (the chunk split, which
reads can go unbuffered, the read-ahead's cancel rule, the size class, a layer's batch plan), `core/expert_tier_plans.hpp` (what the
RAM copy holds and where, the budget's split, the re-rank's moves, the homes, the cache's slots) and `core/read_ahead.hpp` (the pick
rule). The components apply them in the order they are planned.

## Timelines

- The decode thread runs a layer's batch, `blob()` and the lend; the read-ahead worker runs `read_ahead`. They meet only through
  the `AppCache` mutex and the readers' queues.
- The reader threads touch only the slots they were given and the chunks-left counters (atomics).
- The RAM copy is planned, moved and closed on the source's owner thread, between requests or between verify windows; the pool and
  the read-ahead threads only read its places while no move runs.
- `ExpertFileMap` is written only by `open()` and `close()`; everything else reads it.

Each header names its own threads and the lock or queue that guards them.

## Between requests: the re-rank

With the application cache on, before each request the RAM copy swaps its coldest experts for the ones the last requests routed
most and the cache holds whole: at most 1 GiB of copies, no SSD read. A conversation's routing differs from the profile and stays
steady within it. Experts move only between RAM places, so output is unchanged. `--expert-profile-save` saves what the re-rank
learned when the adaptive tier is off.

## Read-ahead: `--read-ahead gpu`

While the CPU pool computes a layer's experts, the GPU runs the next two layers again on scratch rows (each FFN as its shared
expert alone, each QSA layer's attention left out). The second layer's router logits pick the experts to read: each within
`kReadAheadMargin` (0.1) of a token's 10th logit, at most `kReadAheadMost` (32), none a GPU holds. They are read into the
application cache below the layer's own reads. A guessed expert the layer then routes is waited for; one it does not route ages
out. Output is unchanged. The pass needs Flash-Next's widths and every layer on one card; anywhere else the start warns and
read-ahead is off.

## Mistral 5 Nano

It uses the same `ExpertCache` and `FileExpertSource`, under its own rules (`src/models/mistral5/experts.hpp`):

- **RAM:** the file's pages in the OS page cache by default. The RAM copy and the application cache run when asked for.
- **VRAM:** filled from the profile, or without one from the experts the windows route. A window's choices are counted
  when the next begins and their copies land before the one after, so where an expert is computed never depends on a
  copy's timing.
- **Lending:** the last 512 slots go to a layer-by-layer prompt read, and to an image's encode, and get their experts
  back after.
- **Size:** the slots follow the conversation's length, as the caches that grow with it are backed in steps of 65,536
  positions.

There is no peer tier, re-rank or read-ahead.

## Tests

`file_expert_source_test`, `file_expert_homes_test`, `file_expert_repin_test`, `ram_rerank_test`, `read_ahead_test` (EXL3 and
mapped packs), `read_ahead_pick_test`, `expert_read_plan_test`, `expert_cache_per_layer_test`, `expert_cache_segmented_test`,
`expert_profile_save_test`.
