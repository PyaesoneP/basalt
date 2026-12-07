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
