# Prefill/decode work log — Qwen3.8-Flash-Next UD-Q4_K_XL

Machine: RTX 5070 Ti Laptop (12 GB), Core Ultra 9 275HX, 30 GB RAM, Lexar NQ780 NVMe.
All `basalt-bench` numbers below report `power_limit: unknown` (-1, default clocks) unless stated otherwise.
The baseline worktree used for A/B is `/tmp/basalt-base` at commit `a45f34e4`.

## Objective

Diagnose and improve the 16.7K prefill variance (195 vs 257 tok/s) where speed tracked SSD-backed expert reads, then stabilize it without hurting decode. User later asked to adapt Strata's prefill tweaks on a local branch for personal use.

## Investigation findings

- Both diagnostic runs read the same bytes (~150 GB) — the spread was read *rate*, not volume.
- Physical `iostat` reads matched the engine's blob byte counter almost exactly; page-cache reuse was ~zero.
- Cold vs warm after `fadvise(DONTNEED)`: 187.4 vs 185.8 tok/s — page-cache residency was not the cause.
- GPU utilization 10–20% during prefill; drive `r_await` 1.0–2.5 ms, `aqu-sz` ~20 with ~117 KB requests.
- The prompt stager read file-backed experts through a **buffered** fd (`file_extent` → `fd_` from `open_fd_utf8`), so the kernel's 128 KiB readahead capped in-flight data at ~2 MB. Throughput was latency-bound.
- Startup's complement read uses O_DIRECT (`open_unbuffered`) and sustained 2.5–2.7 GB/s with `aqu-sz` 300+ — the reference implementation for the fix.
- Ruled out: SSD temperature (28→45 °C, hottest run fastest), tail `stream_all_min` cliff, swap writes (29 MB during a slow phase), complement bypass (`file_extent` correctly skips pinned experts), placement/CPU share/chunk size.
- A cold-GPU clock (`sm_mhz` 1012 vs 1507) explained one slow new-build run (204.4 tok/s) whose read rate was still 2.20 GB/s — separate from the SSD path.

## Code changes

1. Commit `a45f34e4` — `prefill: read prompt experts without the file cache`
   - `src/models/qwen4exp/prefill/staging.hpp`: `DirectFdCache` holds one O_DIRECT handle per source fd (via `platform::open_unbuffered`), closed with the Stager; `Stager::start()` resolves each file-backed job to it. Existing mmap-copy fallback retained.
   - New CPU test `tests/models/qwen4exp/prefill/prefill_stager_direct_test.cpp`, registered in `CMakeLists.txt`.
2. Local branch `local/group-scratch-mmq`, commit `eb634ff0` — `prefill: hold MMQ group scratch instead of chunk-sized activations`
   - `layout.cpp/.hpp`: `mmq_group_scratch()` (all layers MMQ, no FP16 fallback/fused/FP4 path), `bounds_ints()` sized for sub-ranges, `group_rows_cap(T, n_expert)` using `T + 3·group average` rounded to 64; GU/H/Hq sized to a run's rows; `XqRun` scratch added.
   - `expert_mmq.cpp`: builds per-group runs with relative bounds tables; gate/up reads compacted activation rows from `XqRun`; SwiftGLU/quantize/down use run-local rows; group buffer slots indexed within the 16-slot group.
   - `state.hpp`, `lifecycle.cpp`, `experts.hpp`, `expert_fp4.cpp`: new pointer/state, resized pinned group region, run descriptors, updated call sites.
   - Guard is unconditional for eligible MMQ packs (no tuning flag), per repo rule.

## Config (untracked `basalt_config.json`, not committed)

Qwen entry (final): `"spec": 8`, `"prefill": "auto"`, `"prefill-cpu-share": 0`, `"kv": "int8"`, `"max-context": 131072`. Inkling entry untouched. The pinned values tried along the way were 12,288 and 11,264; see "Live server" below.

## Early diagnostics (pre-fix)

| run | config | result |
|---|---|---|
| diagnostic 1/2 | auto chunk 10,752 | 194.6 / 257.2 tok/s; 150,150 / 150,642 MB; 47,911 / 48,065 blobs |
| cliff A/B/A | 10,752 / 10,496 / 10,752 | 256.0 / 194.7 / 271.6 tok/s — tail-path theory rejected |
| cold / warm | 10,752 | 187.4 / 185.8 tok/s — cache theory rejected |
| pinned ABBA attempt | `--expert-cache` + budget | pathological 4.99 TB reads, ~19 min/run — discarded; auto tiers used thereafter |

## A/B: O_DIRECT fix (`a45f34e4` vs previous build)

Two ABBA sessions, spec 0, 16.7K, page cache dropped before each run:

| run | build | tok/s | read rate | aqu-sz |
|---|---|---|---|---|
| a1 | old | 206.0 | 1.64 GB/s | 23 |
| b1 | new | 296.5 | 2.29 GB/s | 258 |
| b2 | new | 288.5 | 2.24 GB/s | 271 |
| a2 | old | 290.2 | 2.19 GB/s | 25 |
| b3 | new | 204.4 (sm 1012) | 2.20 GB/s | 256 |
| a3 | old | 286.3 | 2.18 GB/s | 25 |
| a4 | old | 198.6 | 1.53 GB/s | 23 |
| b4 | new | 303.1 | 2.32 GB/s | 261 |

Read-rate spread: old 1.53–2.19 GB/s (43%), new 2.20–2.32 GB/s (5%).

## Decode spec sweep (before group scratch)

| spec | conv | struct | prose | mean |
|---|---|---|---|---|
| 1 | 13.15 | 7.12 | 10.79 | 10.35 |
| 2 | 12.70 | 7.29 | 14.21 | 11.40 |
| 3 | 9.56 | 7.09 | 10.69 | 9.11 |
| 4 | 6.76 | 7.75 | 15.11 | 9.87 |
| 5 | 12.74 | 8.83 | 13.96 | 11.84 |
| 6 | 11.48 | 8.55 | 15.67 | 11.90 |
| 7 | 12.65 | 8.76 | 14.59 | 12.00 |
| 8 | 12.95 | 8.48 | 15.01 | 12.15 |

`struct` was slower because it read ~584 MB/token from SSD (RAM-complement hits ~74/token vs ~180–201 for conv/prose).

## A/B: spec 0 vs spec 8 (same build, requested `--prefill 10752`)

| run | spec | prefill tok/s | conv | struct | prose | VRAM free |
|---|---|---|---|---|---|---|
| a1 | 0 | 299.4 | 9.93 | 7.19 | 14.46 | 806 MiB |
| b1 | 8 | 186.1 | 9.83 | 7.70 | 14.90 | 770 MiB |
| b2 | 8 | 180.0 | 13.63 | 8.01 | 11.85 | 770 MiB |
| a2 | 0 | 232.7 | 13.51 | 6.79 | 11.96 | 804 MiB |

Spec 8 reserved the MTP head (+39 MiB) and verify windows, shrinking the expert cache 1,869→1,580 slots. The explicit 10,752 chunk failed `slots + 128 <= cache.slots()` and was halved to 5,376 (818 slots), giving 4 chunks instead of 2 and ~100 GB more reads. Decode gain was ~3–4% mean, concentrated in `struct`.

With `--prefill auto`, spec 8 picked 9,216 tokens (1,335 slots) and measured **286.3 / 289.2 tok/s** — the drafter itself cost little prefill; the loss was the clamped chunk.

## Strata comparison (tuned engine at `/home/pyaesonep/Strata`)

- Tuned config: `--prefill 12288 --spec 4 --resident-budget-gib 18 --pool-workers 4 --adapt-every 1 --adapt-swaps 80 --adapt-decay 0.97`; env `STRATA_PF_GROUP_SCRATCH=1`, `STRATA_PF_HC_REGION=1`, `STRATA_RAM_ADAPT=96`, `RAM_ADAPT2=1`, `RAM_ADAPT_QUEUE=192`.
- `PF_GROUP_SCRATCH`: GU/H/Hq hold one group's rows instead of the chunk's, ~84 KB/token less; `PF_HC_REGION` puts HC scratch in the shared region, ~63 KB/token less. `PF_HC_REGION` was already present in Basalt (`layout.cpp:267–278`).
- Cold Strata prefill: 18,732 tokens 323.8 tok/s; 39,934 tokens 454.9; 70,026 tokens 466.8. Strata decode 4.7–6.8 tok/s; its logs show millions of RAM/VRAM swaps per request (`STRATA_RAM_ADAPT*`), the likely cause of slower decode.
- Local commit `c7c71b360` in the Strata checkout is the `direct-read/STAGE_KEEP` engine patch; `engine-tuned/strata` contains its feature strings.

## Group-scratch sizing and A/B

`bytes_needed` after group scratch (real layout, 16,720-cell KV):

| tokens | bytes | ring |
|---|---|---|
| 10,752 | 3,775 MiB | 256 |
| 11,520 | 3,962 MiB | 256 |
| 12,288 | 4,148 MiB | 256 |
| 13,312 | 4,397 MiB | 256 |
| 14,336 | 4,646 MiB | 256 |
| 15,360 | 4,894 MiB | 256 |
| 16,384 | 5,631 MiB | 384 |

Before the change: 10,752 = 4,448 MiB, 12,288 = 4,913 MiB, 16,384 = 6,652 MiB. Saving ≈0.063 MiB/token.

16.7K pinned runs (group scratch):

| spec | requested | actual chunk | slots | tok/s |
|---|---|---|---|---|
| 0 | auto | 14,592 | 1,581 | 298.4 |
| 0 | 12,288 | 12,288 | 1,394 | 208.2 |
| 0 | 14,336 | 14,336 | 1,560 | 279.2 |
| 0 | 15,360 | 15,360 | 1,643 | 283.7 |
| 0 | 15,872 | 15,872 | 1,684 | 286.6 |
| 0 | 16,128 | 16,128 | 1,705 | 279.1 |
| 0 | 16,384 | halved to 8,192 | 1,058 | 217.2 |
| 8 | 12,288 | 12,288 | 1,391 | 286.0 |
| 8 | 13,312 | halved to ~6,656 | 933 | 176.3 |

Limits: spec 0 (1,869 slots) auto tops at 14,592, explicit at 16,128; spec 8 (1,580 slots) auto 11,520, explicit 12,288. 16,384 fails because the ring deepens to 384 slots, needing ~1,970 slots.

64K prefill A/B (spec 8, auto chunk, spec-0 baseline vs group scratch):

| run | build | chunk | slots | tok/s |
|---|---|---|---|---|
| a1 | baseline | 8,192 | 1,229 | 230.0 |
| b1 | group | 10,496 | 1,244 | 288.8 |
| b2 | group | 10,496 | 1,244 | 277.9 |
| a2 | baseline | 8,192 | 1,229 | 233.3 |

Mean 231.7 → 283.4 tok/s (+22%): 66,617 tokens went from 9 chunks to 7.

Decode after group scratch (spec 8): conv 14.05, struct 9.62, prose 11.68 tok/s. Conv/struct improved vs the pre-change sweep; prose is within its historical range (10.69–15.67).

## Verification

- `tools/greedy_identity.py` (baseline vs group scratch, 48 tokens, 3 fixtures, spec 0, pinned tier 1,869): **GREEDY IDENTICAL**.
- Tests passing: `prefill_stager_direct`, `prefill_mmq_group_scratch`, `prefill_pinned_copy`, `file_expert_source`, `expert_layout`, 4× `prefill_layout`, `prefill_mmq_iq1s`, `prefill_fused_moe`, `prefill_fused_iq`. An earlier fused-test failure was GPU contention with a parallel benchmark; rerun passed.
- Inkling 2 Mini on current build: 16,384 prefill 3,133 tok/s; `conv` decode 71.8 tok/s, clean exit.
- Qwen NVFP4: no pack locally; code guard makes group scratch inactive for FP4 packs, and `prefill_layout_nvfp4` passes. End-to-end untested.

## Live server (`~/run-basalt.sh`, 131,072 context, spec 8)

The server run through the real launcher loads the new binary (`eb634ff0`) and the config values. With `--max-context 131072`, spec 8 reserves ~39 MiB for the MTP head plus draft context/verify windows, leaving **1,451 expert-cache slots** (a spec-0 server session had 1,751).

| config tried | actual chunk | borrowed slots | measured 18.4–18.5K cold prompt |
|---|---|---|---|
| `--prefill 12288` | halved to 6,144 | 890 (2.59 GiB) | 18,506 tokens in 120.6 s = **153.5 tok/s** |
| `--prefill 11264` | 11,264 | 1,306 (3.81 GiB) | 18,439 tokens in 73.9 s = **249.7 tok/s** |
| `--prefill auto` | 10,240 | 1,223 (3.56 GiB) | 18,439 tokens in 63.8 s = **288.8 tok/s** |

12,288 needs ~1,391 slots; with the required 128-slot floor it exceeds 1,451 and `plan_lend()` halves it. 11,264 needs ~1,306 + 128 = 1,434, leaving only 17 slots of headroom. Auto is limited by the 85% cap (`1,223 ≤ 1,233`) and picked 10,240.

**Decision: keep `prefill: auto`.** It adapts as the elastic KV grows. The log shows KV growth in steps of 36,864 cells (+56 MiB) taking ~19–35 expert-cache slots each (`1451 -> 1432`), so a pinned 11,264 chunk would soon fail its fit test and be halved. The cache floor is ~286 slots (256-token chunk + 128), and total KV is capped at 131,072 cells; past that a request is refused. Most live requests reuse context (e.g. 18,434 reused + 24 new), so KV growth costs little prefill in practice.

## Odd numbers / caveats to remember

- First run of a session is often slower (e.g. 206 vs 290 on the same build); never compare a first run against a later run.
- `sm_mhz` 1012 on one new-build run was a cold GPU, not I/O.
- Spec 0 at pinned 12,288 gave 208.2 tok/s while neighbouring 14,336–16,128 gave 279–298 — same chunk count, so read variance, not chunk choice.
- `struct`'s slowdown is routing locality (few RAM-complement hits), not a cache bug.
- Strata's community numbers (4,300 tok/s) are on machines with fully resident experts, not comparable to this SSD-spill setup.
- Live-server 11,264 vs auto both used 2 chunks for 18,439 tokens but measured 249.7 vs 288.8 tok/s — read variance again, so do not attribute the difference to the 1,024-token chunk gap.

## Review follow-ups (2026-11-28)

Code review of the two commits found three gaps; all closed, CPU-only, no server touch:

- The split loop in `eb634ff0` had no unit test. Extracted it verbatim as `detail::mmq_split_runs` (layout.cpp, pure CPU) and added `tests/models/qwen4exp/prefill/prefill_mmq_group_scratch_test.cpp` (15 checks: fit, skewed split, cap boundary equality, lone over-cap expert, empty group, multi-group rel continuity, worst-case `bounds_ints` budget). Call site in `expert_mmq.cpp` now calls the function; behaviour identical by construction.
- `DirectFdCache` keyed on the descriptor number alone; a number reused for another file would have served reads from the wrong handle. Entries now carry `dev`/`ino` (new `platform::file_identity`, `fstat`/`GetFileInformationByHandle`) and a hit with a changed identity reopens. Old handles retire into the cache's close list, never closed under a running job.
- A file whose direct read fails (alignment, FS refusal mid-flight) fell back per job, silently, forever. The first failure now logs once, counts in `DirectFdCache::failed`, and marks the entry degraded so its jobs read buffered afterwards.

### Direct-cache follow-up (2026-11-28)

- The first failure implementation replaced an owned O_DIRECT fd with the borrowed source fd without preserving ownership for the destructor, and jobs had captured the old fd before workers started. `DirectFdCache::Entry` now has an atomic active fd; workers load it immediately before `pread`, so work not yet reading in the same batch switches to the buffered source fd. The old direct fd goes into `retired` and is closed only at cache teardown, after all workers have joined.
- `prefill_stager_direct_test` now covers successful direct/buffered reads, cache hits, same-number descriptor reuse with a different file identity, direct-failure demotion, queued-job fallback, duplicate-failure suppression, and destructor closure of a demoted direct fd. It also retains the ordinary buffered fallback when O_DIRECT is unavailable.

# NVFP4 tuning session (2026-11-29)

Same machine and one NVMe. Numbers below are `basalt-bench --spec 0 --kv int8 --gpu 0` unless stated. The bench labels power `unknown` (NVML's query field returns N/A on this card); `nvidia-smi -q -d POWER` reads **140 W current/max, 65 W default**. Test servers were stopped after each experiment; nothing was pushed.

## Setup and final config

- Deleted `models/Qwen3.8-FN-UD-Q4_K_XL.basalt` (~115 GB); configs untouched at that step.
- Downloaded `models/Qwen3.8-FN-NVFP4-DQ6_K.basalt` via `hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models`.
- Final `basalt_config.json`: Qwen entry `spec 0`, `prefill auto`, `prefill-cpu-share 0`, `kv int8`, `max-context 131072`, `resident-budget-gib 11`, `adapt-every 16`; engine `fit-max-tokens true`, `expert-profile-save /home/pyaesonep/.cache/basalt/qwen4exp-48x512-nvfp4-learned.prof`, `expert-profile-save-every 10`. Inkling entry unchanged.
- Branch `local/group-scratch-mmq`. Cherry-picked from upstream: `67abd39a` (RAM copy leaves room for swap spares), `ddbf0c6b` (O_DIRECT EINVAL fallback), `ef09e81f` (adaptive tier UAF fix), `54445c16` (FP4 header softcaps; comment-only conflict resolved by taking upstream wording). Incremental build clean.

## Prefill

- Live auto allocation: **17,408 tokens**, 384-slot ring, borrowing 1,887 cache slots (4.86 GiB).
- First bench (default max-context sizing): 16K **306.9**, 32K **552.2**, 64K **492.0** t/s.
- 16K cliff: bench sizes `--max-context 16720`, so `auto_ceiling` caps auto at 16,640 for a 16,676-token prompt → 36-token tail → 118.9 GB read vs 74.3 GB when raised to `--max-context 33367`. 306.9 → **462.3 t/s** from max-context alone. Pinned `--prefill 16640`: 284.5 t/s / 116 GB; pinned 17,664: 433.5 t/s / 72 GB.
- Chunk sweep at 16K: 6,144 → 221.4 t/s / 141 GB; 8,192 → 196.0 / 140 GB; 12,288 → 212.0 / 115 GB; 16,640 → 284.5 / 116 GB; 17,664 → 433.5 / 72 GB. Smaller chunks re-stage the file-backed expert set.
- Live >30K prompts: 23,980 @ 287.5, 31,919 @ 278.0 t/s; close to bench only on cold full prompts. Differences vs bench: complement 12.94 vs 14.79 GiB, cache 2,227 vs 2,254, real prompt routing vs repeated filler, KV growth, and swap pressure. The `files ... MB read` counter is cumulative and includes decode — do not read it as prefill bytes.
- Earlier "over 500 t/s" was UD-IQ3_XXS (28.2 GiB experts on SSD), not UD-Q4_K_XL or NVFP4 (44.5 GiB).

## Small-turn diagnosis and experiments

- `flags.cpp:50`: `auto` sets `prefill_auto_fit`; `chunk_plan.hpp:31` fits the chunk to the fresh delta on the 256 grid. `experts.hpp:100` takes the FP4 fused path only at `T >= FP4_MIN_TOKENS = 1024`; below that MMQ. `prompt.cpp:190` skips re-lending only when `want <= p.lent_chunk`, else relayout + refill.
- Latest session: cache 2,227 → 1,990 slots; `deferred (no free RAM place)` 90 times; decode hit 35–45%. Cold deltas of 53–702 tokens ran 9–50 t/s while a 40,582-token delta ran 485.4 t/s. Fixed ~5–17 s per request dominates small deltas.
- Pinned `--prefill 17408` vs auto, both fresh, identical 5-turn drive: 8,148 → 264.2/257.6; 53 → 9.4/10.8; 204 → 49.6/44.8; 827 → 109.6/115.4; 2,421 → 213.1/184.8 t/s. **No-op** — explicit N is a cap, not a pinned chunk; `chunk_len()` still uses `min(m.T, n - delta)`.
- Prototype in worktree `/tmp/opencode/basalt-pf` (branch `local/pf-reread`): rewind `at` to `to-1024` for NVFP4 small deltas so `T` reaches the FP4 path. Built cleanly. 53-token delta: **4.2 t/s / 12.8 s** vs 10.8 t/s / 4.9 s baseline — 2.6× slower, because ~950 extra tokens must have their experts staged from SSD. Abandoned. Worktree left for inspection.

## Adaptive tier and RAM tuning

- `expert-profile-save` enabled: shipped profile was architecture-level (`data/profiles/qwen4exp-48x512.prof`, 24,576 pairs). Learned file starts identical to shipped and diverges with traffic; writes every 10 min / on QUIT. Server skips the flag for Inkling.
- Root cause of "no free RAM place": complement consumed the whole budget, so `expert_source.cpp` cleared `spare_sizes` (`bytes + spare_bytes > budget`) — no `free places` log line, every eviction deferred. Upstream `31174039` fixes this by sizing the RAM copy to leave room.
- Cap test: `resident-budget-gib 11` → `RAM budget 11.00 GiB: 4271 experts`, `allocating 11.99 GiB`, `384 free places (1013 MiB)`. Deferred swaps 90 → **0**, decode hit 67.8% → 84.1% first window, but short-window decode tok/s slightly worse (26.4 → 23.9).
- Decode ABBA of cap vs uncapped base (conv,struct,prose): means base conv 13.34 / struct 7.92 / prose 17.40; cap 9.87 / 9.23 / 11.64; token-weighted 8.95 vs 9.52 (inside spread). Struct helped, conv/prose hurt. Base struct ran at sm 1,852 MHz (cold GPU), so that row is suspect.
- Adapt sweep (cap held, conv+prose, twice each): `every1` 10.13 weighted, `every4` 11.08, `every2 + decay 0.7` 9.17. Hit rates identical → gain is fewer swap rounds, not placement.
- `every16` vs `every4` ABBA: weighted 15.05 vs 11.74; conv 13.72 vs 10.83, prose 16.66 vs 12.61, hit 57–58/63–64% vs 59–60/65%. Recovers uncapped decode speed while keeping working swaps. Applied `adapt-every 16`.
- Effective adapt settings: `adapt-every 16`, `adapt-swaps 96` (saturation cap 384), `adapt-decay 0.85` (single-GPU fast path), no peer.
- After cherry-pick, auto sizing keeps the 384 spares and 4,533 experts in RAM (vs 4,271 capped). Cap-vs-auto ABBA was inconclusive: 16K 268–581, 32K 287–416 t/s, and 64K ended at sm 1,507–1,837 MHz after hours of benchmarking. Kept the cap; no evidence auto is better.

## `prefill-cpu-share` sweep

Share 0 / 0.25 / 0.5 / 0.75 / 1 at 16K/32K/64K (all with `--max-context 66661`, so no 16K cliff): 16K 518/481/468/474/474; 32K 314/413/409/311/321; 64K 607/464/607/661/663 t/s. Contradictory across depths; spread is the known SSD read-rate variance. CPU is AVX-2 only, so share 1 has no reason to help. Kept **0**.

## Other checks

- `parallel` is concurrent request slots (engine `--batch`), not prompt parallelism; each slot gets `max-context // parallel`. Not set (default 1); it would shrink per-slot context and add contention.
- RAM reserve: `--ram-reserve-mib` default 2 GiB; effective floor ~9.9–10 GiB (5.5 GiB file-cache floor + reserve + 2 GiB headroom), complement ~12.9 GiB. Lowering it pushes the machine further into swap on the model's NVMe — rejected.
- Swap: 30 GiB total, ~11–12 GiB available while serving, 4.4 GiB swap used (basalt ~2 GiB), `/swap.img` on the same NVMe as the model. Restarting the server clears it; this is why fresh processes benchmark faster.
- Glue: fused decode MoE kernel `dec_moe_glue`; the UD-Q4 pack's Q4_K/Q5_1 and Q4_K/Q8_0 layers (types 12/7, 12/8) fell back to split kernels. NVFP4 experts are covered — no such warnings.
- Power: 140 W cap at max, default 65 W; bench's "unknown" is a NVML query-field limitation, not an absent cap.

## Open

- No definitive cap-vs-auto result; needs a cooled-down, higher-repetition A/B.
- `prefill-cpu-share` result is noise-limited; a definitive value needs repeated ABBA sweeps.
- The re-read prototype was abandoned; small-turn prefill remains ~5–17 s fixed cost per request.

# IQ4 switch and quick calibration (2026-11-29)

- Downloaded `models/Qwen3.8-FN-UD-IQ4_XS.basalt` (97,645,345,884 B); switched the Qwen config entry to it. Backups: `basalt_config.json.bak-before-iq4-calibrate`, `basalt_config.json.bak-calibrate-20261129-213804`. Learned profile copied to `qwen4exp-48x512-iq4-learned.prof` so the NVFP4 profile is untouched. The entry's `alias` still reads "NVFP4" — display only, left alone.
- Local tool `~/.local/bin/basalt-calibrate` (outside the repo; Basalt deliberately removed Strata's setup/calibrate in `c2b17f34`). It checkpoints after every candidate and supports `--resume`; the standard `basalt-bench` mode can be stopped and continued. Quick mode drives Basalt's own `ProcessEngine` with 128-token answers (512 for the adaptive tier) and 4K-token fresh prompts, matching Strata's proxy method rather than full fixtures.
- Quick sweep, 2 interleaved rounds, medians (tok/s): adaptive default 13.79 / `1/160/0.97` 13.70 / `16/96/0.85` **14.59**; prefill-cpu-share default(0.6) 54.11 / 0 55.12 / 0.5 55.31 / 1 55.21; pool-workers default(15) 10.57 / 12 12.07 / **8 12.63** / 10 10.29 / 7 12.45 / 3 10.84; resident-budget default(auto) 54.88 / 9 55.29 / 11 55.14; spec default(MTP 8) 11.04 / **0 12.25**.
- Applied: `adapt-every 16`, `adapt-swaps 96`, `adapt-decay 0.85`, `pool-workers 8`, `spec 0`. Suppressed two reported "default" winners: removing `prefill-cpu-share 0` would switch to the engine's 0.6 default for a ~2% (noise) gain, and dropping `resident-budget-gib 11` showed no gain over auto (all within 1%). Suppression is recorded in the report.
- Non-monotonic pool-workers (10 slower than both 8 and 12) is a variance flag; 8 beat default in both rounds with no overlap.
- Live server restarted with: `resident-budget-gib 11 --adapt-every 16 --adapt-swaps 96 --adapt-decay 0.85 --pool-workers 8 --spec 0 --prefill auto --prefill-cpu-share 0 --kv int8 --max-context 131072`, IQ4 profile, 2,448 VRAM cache slots, 4,838 experts in the 11 GiB RAM complement, 384 swap spare places. 39.6 GiB of experts are actually read from SSD (50.64 GiB not in VRAM minus the RAM copy).
- Quick-mode numbers are short-answer proxies, not `basalt-bench` results; the standard-fidelity checkpoint `iq4-20261129-1909.json` retains its six round-0 adaptive numbers and can be resumed later.

# P4 EXL3 direct-handle hardening (2026-12-06, opencode session + Hermes finish)

- Plan item P4 (`Basalt-Improvement-Plan-2026-12.md`): `FileExpertSource`'s unbuffered descriptor lifecycle hardened against the pf-reread review findings. Implemented in the interrupted opencode session (`ses_db6b55fe4ffe`), finished by Hermes after the session died on the free-tier quota.
- Semantics: each `ExtMap` owns `direct_live` (`shared_ptr<atomic<int>>`), shared by every `FilePiece` cut from the file; readers re-load it right before each read (a demotion by one task stops every task, no per-job retry of a refused descriptor). A short chunk/span read CASes it to -1 once (`demote_direct`), logs `EXL3 direct read failed (...)`, and the bytes come from the buffered descriptor/mapping. Dev/ino identity of the buffered vs unbuffered open is checked at open; mismatch keeps that file buffered with a warning.
- Fixes landed on top of the session's diff: (1) `FilePiece::direct_live` was `const atomic<int>*` but `demote_direct` CASes through it - dropped the const; (2) test missing `#include "basalt/platform/file.hpp"`; (3) pre-existing link gap from `f523dc7c`: `fp8b::moe_blob_bytes`/`moe_workspace_bytes` (host layout math) lived only in `fp8block.cu`, so any CPU-only target pulling `native_expert.cpp.o` (this test) failed to link - moved both into `src/kernels/cpu/fp8block.cpp`.
- Verified: `file_expert_source_test` PASS (incl. new `test_direct_demotion`: short O_DIRECT read -> fallback == mapping, descriptor demoted, later reads buffered - the demotion warning line is emitted by the test itself). Full `basalt` binary links clean after the TU move.
- NOT yet done (needs an engine restart window, owner's call): EXL3 prefill perf no-regression check on a rebuilt `bin-qwen4exp/basalt`. The live server still runs the pre-change `bin-qwen4exp/basalt`; note `bin/basalt` was relinked with these uncommitted changes during link verification (FP8 model's engine-bin - a model load picks them up).
- Left uncommitted for owner review: `expert_source.{hpp,cpp}`, `file_expert_source_test.cpp`, `fp8block.{cpp,cu}`. `basalt_config.json` diff is unrelated Dec-5 leftovers.
- Update 2026-12-07: the link gap the TU move left behind is fixed by making `moe_blob_bytes`/`moe_workspace_bytes` **inline in `include/basalt/kernels/fp8block.hpp`** (pure layout arithmetic over the header's `kBlock`; one source, so kernels-only test targets — `dense_tc_parity` failed to link after the move to `kernels_cpu` — and CPU-only targets both resolve it; no CMake changes). Re-run after the fix, both module builds: `file_expert_source_test`, `dense_tc_parity`, `prefill_stager_direct_test`, `prefill_width_{qwen4exp,qwen4moe}_test` ("every row matches the 512-row run bit for bit"), `ple_reader{,_qwen4moe}_test --selftest` (qwen4moe incl. `PleTable::prefetch_batch: OK`) — all PASS.
- Update 2026-12-07: the live server now runs the P4-containing `bin-qwen4exp/basalt` (deployed 01:14, engine restarted 01:27 via unload + auto-load; clean load, zero fallback warnings — those five were the `45dd35c0` dense_tc delegation, verified bitwise + engine-side the same night). The EXL3 prefill perf no-regression A/B is still outstanding (needs a no-P4 baseline build and restart windows).

# P4 commit and verification-window status (2026-12-07 13:35)

- **P4 committed** as `5a977f4f` ("expert source: a short direct read demotes the file, and the bytes come buffered") at 12:40. It carries `expert_source.{hpp,cpp}`, `file_expert_source_test.cpp` (+`test_direct_demotion`), the `fp8block.hpp` inline layout fix, and the P4 worklog entry. Commit decision: keep.
- A/B assets are staged. The no-P4 baseline (`45dd35c0`) is built at `bin-qwen4exp/basalt` (13:24, sha256 `86ffd36b174e…`), and the P4 build is `bin/basalt` (12:41) plus `bin-qwen4exp/basalt.bak-20261207-011406` (the 01:14 deployment). The P4 binary served EXL3 from 01:27 until the 13:24 baseline staging, with a clean load and no fallback warnings.
- **P1 step 0 answered in the live FP8 window** (engine started 13:25): `/metrics` reports `spill: 2741/10240 experts, 8,624,545,536 B`; the engine holds two O_DIRECT descriptors on `Qwen4-35B-A3B-FP8.basalt` (`/proc/<pid>/fdinfo`, flags `0140000`); request records show SSD shares of 3–16% (`r_0426`: 31K prompt, `ssd_share` 0.078). The `file_extent` → stager → `DirectFdCache` path fires; the resident complement does not cover these experts. The A/B (pre-P1 `74f3affc` vs current) still needs exclusive GPU time.
- **P2 step 0 answered for qwen4moe as well**: the FP8 PLE row is 128 B, so a verify window asks for 16 × 128 = **2,048 B/token**, against ~60–161 MB/token of SSD expert reads (320 routed slots/token × 3.15 MB/expert × 6–16% SSD share). The 1M-row cache (~128 MB) cannot hold a meaningful fraction of 320M rows. Same four-to-five-orders gap as EXL3 → the P2 A/B is skipped on both modules; the upstream commits stay in the engine.
- **P5**: the kernel width test passed both modules ("every row matches the 512-row run bit for bit"); the engine-level width A/B is the remaining half and belongs to the FP8 window.
- No benchmark was started while the server was loaded: the FP8 engine holds 11.0/12.2 GiB of VRAM, so `basalt-bench` needs an unload/restart window.

## P4 prefill no-regression A/B (2026-12-07)

- Method: `basalt-bench -p 16384` on `models/Qwen3.8-FN-EXL3-4.18bpw.basalt`, ABBA, three pairs; `--adapt-every 0` and the live serving flags (`--spec 0 --kv int8 --prefill-cpu-share 0 --resident-budget-gib 14 --direct-cache-gib 4 --ram-reserve-mib 512 --max-context 131072`); model page cache dropped with `fadvise -a dontneed` before every run. Baseline = `bin-qwen4exp/basalt` (`45dd35c0`), P4 = `bin/basalt` (`5a977f4f`).
- Prefill (16,676 prompt tokens), tok/s: baseline 405.6 / 334.9 / 369.6 (mean 370.0 ± 35.4), P4 368.1 / 372.3 / 381.3 (mean 373.9 ± 6.7). No regression; P4's spread is the tighter one.
- Read volume per run was 5.56–5.79 GB / 6,644–6,808 file blobs in every arm, so placement and routing were comparable. Decode after prefill was 4.4–4.8 tok/s in the first baseline pair and 8.8–9.8 in the later runs; the third pair's baseline read 9.5 vs P4 9.8, so the slow rows were run state (cold clocks), not P4.
- Raw JSON/logs: `/tmp/opencode/p4-{base1,base2,base3,p4a,p4b,p4c}.json`.
- Deployment note: `bin-qwen4exp/basalt` now holds the **no-P4 baseline** (`45dd35c0`, sha256 `86ffd36b174e…`) for the A/B and must be restored afterwards. Restore source: `bin/basalt` (`5a977f4f` post-commit, sha256 `c7f2ad37703d…`); the older `bin-qwen4exp/basalt.bak-20261207-011406` (sha256 `850f2af7dc12…`) is the pre-fix P4 build that served 01:27–13:24. The live config's EXL3 entry points at `bin-qwen4exp/basalt`, so leaving it as the baseline would silently serve pre-P4 code.

# P1 step 0 corrected: the direct path demotes on FP8 (2026-12-07 14:05)

- **The FP8 direct path never carries a read.** `strace -f -e pread64` on `basalt-bench` shows five `pread64(fd, buf, 3146496, off) = -1 EINVAL` calls, then `prefill: warning: unbuffered read failed on fd 43: its experts read through the file cache`. The expert blob is 3,146,496 B = 256 (mod 512); the pack's blobs sit on a 256-byte grid and ext4 has 4 KiB blocks, so the length (and half the offsets) are invalid for O_DIRECT. `DirectFdCache::mark_failed` demotes that file for the rest of the session; all later reads are buffered.
- The live engine did the same: `~/.cache/basalt/423eacec0c7e40ad/engine.log` line 17333, `12-07 13:09:20 prefill: warning: unbuffered read failed on fd 42`, at the start of the user's 17,661-token request. The two O_DIRECT descriptors seen in the earlier step-0 check were opened and then retired; they prove the attempt, not a successful direct read.
- Consequence: the P1 A/B measured buffered vs buffered (plus five failed syscalls and the in-flight memcpy fallback in the current arm). It is not evidence for or against P1's design.
- **Bench vs real use, same binary and flags:** clean-box `-p 16384` = 1,255 / 1,555 / 1,534 / 1,578 tok/s (pinned 16 GiB and live-flags runs); live engine log = 464 tok/s at 17,661 tokens, 441 at 31,074, 366-369 at ~139K (cold, 0 reused). The live box at 13:08 had 1.1 GiB in swap, 8.8 GiB RAM available, 7.47M major page faults and 13/42 threads on disk; the bench starts with 21-25 GiB free after fadvise (fincore 0 B).
- Drive: Lexar NQ780; 3 MiB reads = 1.0 GB/s single-queue, 5.7 GB/s with 8 parallel O_DIRECT streams. The bench's 29.7 GB / 10.7 s (2.8 GB/s) is within the drive's parallel ceiling; the live 25.7 GB / 38 s (0.68 GB/s) is the anomaly, consistent with swap/page-cache churn.
- **Fix direction:** align the direct span (offset round-down, length round-up), return the blob at its shift, size ring buffers +512 B, and test a 256-grid file. Then repeat the A/B at 16K and at 139K.

# P1 fix: the direct path now carries FP8 reads (2026-12-07 14:42)

- **Change** (`include/basalt/prefill/stager.hpp`, `tests/prefill/stager_direct_test.cpp`): a file-backed job reads the 4 KiB-aligned span that holds its blob (`off & ~4095`, length rounded up), keeps the blob at that span's shift, and `wait()` returns `buf + shift`; the memcpy fallback lands at the same shift. Ring buffers gain 8 KiB of span headroom (max over-read is 8,190 B), and a pageable buffer that is off the grid reads through the source descriptor instead of the O_DIRECT one. 4 KiB covers both 512e and 4Kn drives without asking the volume. The unit test now reads a blob at offset 256 / length 769 and checks its bytes and that the entry stays direct.
- **Real pack:** `strace -f -e pread64` on a 16K bench run: **0 EINVAL**, 28,592 preads, **0 `unbuffered read failed`**, 9,353 file blobs / 29,429 MB through the direct descriptors, prompt 9,122.8 ms = **1,827.9 tok/s** (the broken arm before the fix: 1,555.6 / 1,534.2 tok/s).
- **A/B at 16K** (`-p 16384`, pinned `--resident-budget-gib 16`, `--adapt-every 0`, static profile, page cache dropped, settle before each run): fixed arm **1,744.1 / 1,768.0 / 1,771.4 tok/s** (9.56 / 9.43 / 9.41 s; min free RAM 3.0 / 2.9 / 3.2 GiB; no swap-in). Base `74f3affc`: **1,545.5 / 663.9 / 1,697.2 tok/s** (10.79 / 25.12 / 9.83 s; min free RAM 0.22 GiB every run; 5.10 / 5.60 / 5.68 GiB swap). The 663.9 row is the base arm's swap-thrash outlier.
- **A/B at the live shape** (`-p 139264`): base **1,772.5 tok/s** (79.8 s, 224 MB free) vs fixed **1,972.0 tok/s** (71.8 s, 4.7 GB free).
- **Odd-number note:** the first A/B attempt, without a settle or memory sampling, had a 2x spread in both arms (fix 7.5-14.3 s, base 8.4-17.0 s). `vmstat` shows the cause: the buffered arm drives free RAM to ~0.22 GiB and blocks 15-22 threads on disk with 3.5-52 MB/s swap-in; the next engine inherits that state. After a settle and memory sampling, the fixed arm's spread is 0.8%, the base arm's 57%. The spread was run state, not the stager.
- **Not yet closed:** the bench at 139K is 1,772-1,972 tok/s while the live engine was 366-369 tok/s; the live FP8 engine (`bin-qwen4moe/basalt`, `992f9e22-dirty`) used the learned profile with a 17.44 GiB RAM tier, 1,960 GPU slots and adaptive swaps on, demoted at 13:09:20, and ran with 1.1 GiB swap / 7.5M major faults on the box. The bench with the live flag set (learned profile, `--adapt-every 1`, `--vision`) auto-placed at 13.91 GiB / 3,633 spilled experts and read 1,578 tok/s, so profile and flags are not the whole gap. The fixed binary has to serve a real request before the live gap is explained. Raw JSON/logs: `/tmp/opencode/p1mem-ab/`, `/tmp/opencode/p1long/`, `/tmp/opencode/p1fix-strace/`.
- **Binary provenance:** `build-qwen4moe/bin/basalt` is the fixed qwen4moe engine. Building `build-qwen4exp` relinked `bin/basalt` (the qwen4exp target's output is `bin/`), so `bin/basalt` is now `5a977f4f` + this stager fix, not the earlier `c7f2ad37`; the stager change is inert for EXL3's piece jobs, so the P4 verdict stands. `bin-qwen4exp/basalt` still holds the no-P4 baseline and must be restored from the new `bin/basalt`.

# Live FP8 stall diagnosis: the PLE table, not the experts (2026-12-07 15:45)

- **What happened after the P1 fix was deployed:** every live FP8 request of ~17K tokens
  dies with "no progress for 60 s ... layer 1 of the prompt chunk from token 0" (watchdog,
  `protocol.cpp:384`, hardcoded `limit = 60`). Four engine kills between 14:58 and 15:17.
- **The stall is the PLE, proven four ways.** At the stall: the expert pool had 0 of 0 jobs
  (15 workers sleeping), the GPU had been rung 0 times ("the GPU finished in 48 ms" at
  release), one thread sat in D on `folio_wait_bit_common`, major page faults grew
  1,150-2,650/s, and `rchar` was frozen (no read() traffic). Layer 1 is where `ple_land()`
  waits on the chunk's `ple_gather` (`inputs.cpp:72` issues it async at chunk start;
  `layer.cpp:20` waits at layer 1).
- **Why the gather is slow:** FP8 is the only PLE format that does not use `PleReader`.
  `PleTable::open_fp8` does `(void) io` and maps the table's 11 shard files
  (`models/Qwen4-35B-A3B-FP8/model-00001..11-of-00033.safetensors`, 160,003,584 rows of
  128 B = 20.48 GB); rows are then read by `read_row` -> `fp8_row` -> a pointer dereference,
  i.e. **one synchronous random 4 KiB page fault per row**, single-threaded, with no
  readahead (`impl_->data == nullptr` skips `prefetch_mapped_rows`) and no row cache.
  EXL3 is the opposite: `open_exl3` demands `--ple-io direct` and reads through `PleReader`
  (4 KiB O_DIRECT page reads, up to `--ple-inflight` in flight, row cache).
- **The arithmetic:** a 17,664-token chunk needs 282,624 rows on ~275K distinct pages
  (~1.1 GB working set). `fincore` shows **0 pages resident** in the shard files right now,
  with ~1.1 GB RAM available and 7.1 GB of swap in use: every fault is a cold read under
  memory pressure at 0.4-0.9 ms, so one chunk takes > 60 s and the watchdog kills it.
- **This is also the ~300 tok/s, and the bench-vs-live gap.** The old engine (13:09-13:25,
  experts all in RAM, "no file reads") took 38.0 s for the 17,661-token prompt and 47.5 s
  per 17.6K chunk at 139K (380 s) - the bench does the same chunk in 9.4 s. The bench ran
  with the shard files in the page cache (machine had headroom, fixtures are random tokens
  so the working set is real); live runs with the cache squeezed and the shards evicted.
  The P1 fix is real for expert reads (+11% at 139K) but invisible live while PLE dominates
  the chunk.
- **Fix options (owner's call):**
  - **A (engine, quality-neutral):** route FP8 rows through `PleReader` like every other
    format - one reader per segment file (rows bucketed by the segments' row ranges), the
    reader already handles the unaligned table offsets (1984/2106 B: `at / PAGE * PAGE`)
    and rows crossing a page. Deterministic ~0.3-1 s per chunk regardless of memory state.
    Needs a bit-compare test (reader rows vs mapped rows) and a live A/B.
  - **B (config, no code):** the live FP8 entry sets no `--resident-budget-gib`, so the
    engine pins 16.46 GiB of experts and leaves ~3 GB of cache. A smaller budget frees page
    cache for the PLE working set at the cost of more SSD expert reads per request.
  - **C (one line + rebuild):** raise the hardcoded 60 s watchdog limit. Stops the kills;
    chunks still take 60-90+ s (~300 tok/s, the status quo ante).

# PLE fix: FP8 rows through the readers (2026-12-07 16:10)

Option A from the diagnosis above, implemented and unit-tested; deployed to
`bin-qwen4moe/basalt` (old kept as `basalt.bak-20261207-160810`), awaiting the owner's
server restart for the live A/B.

- **The change** (`src/models/qwen4moe/kernels/ngram.cpp`, `include/.../ngram.hpp`,
  `src/ngram/ple_reader.cpp` + hpp, `tests/ngram/ple_reader_test.cpp`):
  - `open_fp8` in Direct mode (the default) opens **one `PleReader` per segment file** -
    11 readers for the 11 shard files. `--ple-inflight` (256) and `--ple_row_cache` (1M
    rows) split across the segments (~23 reads and ~95K rows each; ~253 reads and ~1.05M
    rows in total, the totals stay as asked), keepalive per reader. The 20.48 GB mapping is
    dropped when the readers open; any open failure falls back to today's mappings with a
    warning. `--ple-io ram` keeps the mappings unchanged.
  - `fp8_gather` buckets a request's rows by segment (segment-local indices), **issues all
    segments' requests before collecting any** - the readers run concurrently, so the drive
    sees the whole table's page reads at once - and decodes to the rows' original positions.
    Prefill (`gather_rows`), decode (`collect`, `gather`, `read_row`) and `warm_rows` (fetch
    without decode) all go through it. `close`, `cache_rows` (sums the readers),
    `rearm_keepalive` and `set_injected_delay_us` follow the readers too.
  - `PleReader::open` gained an optional `workers` argument (default 0 = the platform
    default, so the GGUF/EXL3 paths are unchanged). Without it eleven readers would start
    eleven defaults' issuing pools (2,816 threads); FP8 passes depth+8 per reader (~350
    total). The reader's worker only submits with a free in-flight slot, so the pool size
    only has to cover the reader's depth.
- **The test** (`fp8_table_check` in `ple_reader_qwen4moe_test`): a synthetic 3-segment FP8
  index with the real index's unaligned offsets (1984/2106/3133 B), rows that straddle a
  4 KiB page, out-of-range rows and multi-segment batches; the reader arm and the mapped arm
  are bit-compared across `read_row`, `gather_batch`, `issue`+`collect`, `gather` and
  `warm_rows`. It caught a real bug on the first run - global row indices passed to readers
  that expect segment-local ones, masked by segment 0 (failures started exactly at row
  5000) - which is the evidence the comparison is not vacuous. All green; the qwen4exp tree
  rebuilds and its selftest passes (the `PleReader` change is a no-op there).
- **Expected:** a 17.6K chunk's PLE goes from > 60 s of cold page faults to ~0.2-1 s of
  queued page reads regardless of memory state; decode PLE from ~8-14 ms/token of faults to
  reader reads (mostly row-cache hits). Quality-neutral by construction: both arms call the
  same `Impl::decode` on the same raw bytes.
- **Pending:** the commit (owner's call), the bench A/B (`-p 16384`, shard cache dropped,
  old vs new - needs the ~23 GB window the NVFP4 engine holds) and the live A/B after the
  server restart: real ~17K/139K FP8 requests against the 464.2/365.7 tok/s records.

## PLE fix live A/B (2026-12-07 16:20)

Server restarted on the deployed binary; engine log at 16:10:15 confirms the new path:
`n-gram table: FP8 (160003584 rows of 128 bytes, scale 0.00512695) read from 11 files
through unbuffered readers (23 page reads in flight each)`.

| prompt (0 reused) | old engine (mmap PLE) | new engine (readers) | speedup |
|---|---|---|---|
| 31,074 / 31,619 tok | 440.6 tok/s (70.5 s) | 1,511.2 tok/s (20.9 s) | 3.4x |
| 138,970 / 145,006 tok | 365.7 tok/s (380 s) | 1,754.1 tok/s (82.7 s) | 4.8x |

- **No watchdog kill since the deploy**: the last "no progress for 60 s" was 15:17 (old
  engine). Prompts that used to be killed at >= 15K tokens now complete; 145K reads in 82.7 s.
- The speedup grows with prompt size (3.4x at 31K, 4.8x at 145K): the old engine's per-chunk
  PLE cost exploded under memory pressure as the prompt grew; the new one's is bounded.
- **Odd number, suspected cause:** the first 145K request decoded at 14.7 tok/s (old engine's
  139K decoded at 27.6). Not the PLE: this boot resident fewer expert GiB (14.71 vs 17.43 -
  less free RAM at load), the request read 332K blobs from the file (vs 68K), and the elastic
  KV grew mid-decode, squeezing the expert cache (1471 -> 1450 slots). The next request at the
  same context decoded at 31.9 tok/s in the same engine state.
- Quality: `17 * 23` -> `391`; the bit-compare test proves the reader and mapped arms return
  identical bytes, and both arms call the same decode.
