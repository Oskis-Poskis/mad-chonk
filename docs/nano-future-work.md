# Nano future work — kernel notes (2026-12-20)

Status: paused with no accepted kernel changes this round. Working tree is clean at
`c22bbaa`; the shipped kernel baseline is `23bf764` (4-row K=768 kernel + RPG/X_DIV
specialization) plus the IQ1_S compact shared LUT in `5242599`.

> 2026-12-21 update: long-context work landed on top of this baseline and Nano's default
> `--ctx` is now `131072`. The 2026-12-20 decode-kernel notes below are otherwise historical.

## Long-context 128K (2026-12-21)

- Decode indexer score (`nano_attn_score_w.comp`): warp-per-key with `KPW=4` keys per warp
  (4 query-head vectors kept in registers across the 4 keys), grid `* 8` workgroups instead of
  `* 32`. Bitwise identical to the old kernel on synthetic scores at positions 0, 3k, 40k,
  119810 and 131k.
- Decode top-k for `nkv > IDX_TOP` (position ≥ 2048): replaced the single-workgroup kernel with a
  parallel radix select in `crates/engine/src/nano/topk.rs` and five kernels:
  `nano_attn_topk_{hist,find,count,scan,write}.comp`. `hist` uses a per-workgroup 2048-bin LDS
  histogram and flushes only nonzero bins (`HIST_GRID=192`), cutting its 120K timed cost from
  ~500 us to ~55 us/step total across the 8 sparse layers. Total long-context top-k is ~190 us
  per decode step (hist 56, write 68, find 29, count 24, scan 14); `nkv <= IDX_TOP` stays on the
  original single-workgroup path.
- Prefill attention originally ran in 384-token sub-batches (`PF_ATTN_BATCH`), now 192 (see the
  prefill chunking section below) for score / top-k / sparse WMMA; the score buffer is
  `PF_ATTN_BATCH * ctx * 4` bytes instead of `PF_CHUNK * ctx * 4` (96 MiB vs 2 GiB at 128K). `nano_attn_score_wmma.comp` early-returns workgroups past the
  sub-batch's max position, and `nano_attn_topk_b.comp` uses coalesced vec4 histogram/count passes.
  At 128K the smaller arena lets the loader keep more expert bytes on device: 21.9 GiB device +
  2.6 GiB host (6 hot-cache layers, 400.6 MiB) vs baseline 21.6 GiB device + 2.9 GiB host
  (7 hot-cache layers, 723.6 MiB).
- Server results at 131072 context, RX 7900 XTX, `UD-IQ2_XXS`, 512 generated tokens:
  - h9: decode 172.8 / 173.1 / 163.6 tok/s (reason/copy/long), long128k 156.8 tok/s; prefill
    1497.6 / 2399.3 / 2735.2 tok/s, long128k 2553.4 tok/s (TTFT 46.92 s).
  - baseline h9 long128k: decode 132.1 tok/s, prefill 2087.2 tok/s, TTFT 57.40 s → +18.7%
    decode, +22.3% prefill.
  - default h10: 167.7 / 171.8 / 162.5 tok/s, long128k 155.4 tok/s; long128k prefill 2562.6 tok/s,
    TTFT 46.75 s.
  - 32K h9 holds the baseline: decode 173.6 / 174.1 / 165.5 tok/s (baseline 174.6 / 174.7 / 166.4),
    prefill 1591.7 / 2520.5 / 2862.7 tok/s (baseline 1589.1 / 2548.2 / 2875.4).
  - Interleaved 300-step ABBA A/B at 128K h9 matched hashes on every prompt: decode 171.9 / 172.7 /
    163.9 vs baseline 172.4 / 171.1 / 163.9 tok/s; prefill 1519 / 2395 / 2733 vs 1454 / 2242 /
    2679 tok/s. Long128k pair: 153.9 vs 132.3 decode, 2563 vs 2083 prefill, TTFT 46.74 vs 57.52 s,
    same hash.
  - All four 512-token prompts produce the exact baseline token hashes (`862903192aadbb1e`,
    `1d69e998e9313053`, `3ecae1a098a5af07`, `248be7484ea8dc3a`).
- Validation: `nano::tests::topk_select` and `nano::topk::tests::parallel_long_topk_matches_cpu`
  (GPU vs CPU sort up to 131072 keys, ties/all-equal/bimodal), greedy-vs-reference e2e (16 generated
  tokens, worst KL 1.4e-9), `./check.sh --quick`, `tools/lint-lines.sh`, `cargo fmt --all --check`,
  Clippy, and interleaved A/B. Artifacts are under
  `/home/samsepi0l/amd-engine/ab-20261220/nano-ctx/`.

## Q8 K/V cache (2026-12-21)

- Default attention K/V cache is Q8_0 (272 B per 256-wide row: 8 f16 block scales + 256 i8
  quants); the indexer key cache stays f16 (256 B). Per sparse layer a token takes 800 B vs
  1280 B in f16, saving 460.8 MiB at 128K and 921.6 MiB at 256K. `--kv q8|f16` selects the
  format (default `q8`).
- Implemented in `crates/engine/src/nano/kv.rs` (`NanoKv` layouts, `load_weights_kv`,
  `NanoDecoder::new_kv`, snapshot/MTP strides) and the Nano attention kernels: `put_q8` in
  prep / prep_b, Q8 reads in sparse / sparse_h4, and dequant-to-f16 staging in the prefill
  WMMA kernel. The loader budget, snapshot sizes and prefill arena all follow the selected
  cache format.
- Measured on RX 7900 XTX with `UD-IQ2_XXS`, default `--host-expert-layers 10`, 512 generated
  tokens:
  - 128K: Q8 decode 161.2 tok/s, prefill 2659.8 tok/s, TTFT 45.04 s (long128k); f16 baseline
    157.7 / 2604.9 / 45.99 s (+2.2% decode, +2.1% prefill).
  - 256K: Q8 decode 149.7 tok/s, prefill 2289.6 tok/s, TTFT 102.79 s (long250k); f16 baseline
    143.1 / 2219.9 / 106.02 s (+4.6% decode, +3.1% prefill). Placement at 256K: 21.4 GiB
    device + 3.1 GiB host experts (7 hot layers) vs f16 20.5 GiB + 4.0 GiB.
  - Interleaved 300-step ABBA at 128K: Q8 decode 162.9 / 177.3 / 168.2 vs baseline
    162.1 / 173.9 / 164.5 tok/s (reason/copy/long); prefill 1561 / 2502 / 2823 vs
    1534 / 2431 / 2763 tok/s. Token hashes are stable within each format and differ between
    Q8 and f16 as expected.
- Validation: `nano::tests::topk_select` (GPU vs CPU sort through 40k keys, ties/bimodal),
  `nano::topk::tests::parallel_long_topk_matches_cpu` (through 131k keys), greedy-vs-reference
  e2e on Q8 (15/16 argmax, 1 near-tie at 0.0107 logit margin, worst KL 2.4e-3) and the 2100-token
  selection path (exact last token, KL 7.5e-4), `./check.sh --quick`, `tools/lint-lines.sh`,
  `cargo fmt --all --check`, and Clippy.

## Q8 KV cache assessment (2026-12-21)

- Nano's f16 sparse-attention caches cost 1280 B per token per sparse layer (K 512 + V 512 +
  indexer key 256); across the 8 sparse layers that is 10 KiB/token, 1.25 GiB at 128K and
  2.5 GiB at 256K. At 256K the prefill score scratch also doubles 192 → 384 MiB.
- Qwen4 already has reusable Q8_0 K/V code (`attn_prep.comp`, `attn_sparse.glsl`, `pf_attn_q8.comp`,
  `pf_attn_tiles.glsl` dequant-to-LDS staging; 272 B per 256-wide row with f16 scales), but keeps
  its indexer keys f16 and its addressing is Qwen4-specific.
- Recommended first step: Q8 K/V + f16 indexer key behind per-plane switches. It saves 480 MiB at
  128K / 960 MiB at 256K without changing top-k selections; all-Q8 would save 600 MiB / 1.2 GiB
  but quantizing `ikc` touches the dominant long-context score scan and can change selected
  tokens. K/V-only is nearly decode-neutral because the f16 indexer scan dominates traffic.
- Even all-Q8 at 256K would still need ~2.9 GiB host experts (Q8 K/V + f16 IK ~3.1 GiB) vs 2.6 GiB
  at 128K, so quantized KV reduces but does not eliminate host offload. Implementation also needs
  loader/layout budget updates, snapshot/MTP strides, and validation
  (quantizer-cell parity, KL/top-1 gates, greedy identity, exact/Jaccard top-k match, interleaved
  A/B).

## Prefill chunking and page-fault investigation (2026-12-21)

- Prefill tuning on RX 7900 XTX, `UD-IQ2_XXS`, `--host-expert-layers 10 --kv q8`,
  `--ctx 131072|262144`, `bench-endpoint --n 256`, single seed:
  - 128K `1024/384`: `long` 2750.4 prefill tok/s, TTFT 6.69 s, hash `e2f58ee4d9fad3e4`;
    `long128k` 2599.1 tok/s, 46.10 s, hash `cba7a2c9824c4fc1`.
  - 128K `2048/384`: `long` 3037.2, `long128k` 2889.4 (earlier pair run, decode 151.5 / 142.9).
  - 128K `2048/192`: `long` 3280.1, 5.61 s; `long128k` 3063.4, 39.11 s; hot cache 5 layers,
    6 tensors, 121 slots/layer, 550.2 MiB; placement 22.2 GiB device, 2.3 GiB host.
  - 128K `4096/192`: `long` 3526.7, 5.22 s; `long128k` 3313.8, 36.16 s; hot cache 5 layers,
    8 tensors, 187 slots/layer, 1034.3 MiB; placement 21.7 GiB device, 2.8 GiB host.
  - 128K `4096/128`: `long` 3409.2, 5.40 s; `long128k` 3197.8, 37.47 s; same placement/hot cache.
  - 256K `1024/384` fit chunk 960: 5-seed baseline medians `long` 2411.4, `long250k` 2242.1 tok/s,
    TTFT 104.97 s; earlier single-seed 2048/384 `long` 2965.0, `long250k` 2635.4.
  - 256K `2048/192`: `long` 3158.4, 5.83 s; `long250k` 2787.1, 84.45 s, hash
    `ffe2edf5bf6f580a`; hot cache 6 layers, 9 tensors, 90 slots/layer, 550.5 MiB.
  - 256K `4096/192`: `long` 3444.8, 5.34 s; `long250k` 3035.9, 77.52 s, same hash; hot cache
    9 layers, 11 tensors, 145 slots/layer, 1029.7 MiB; placement 20.9 GiB device, 3.6 GiB host.
  - Decode stayed within noise in these single-seed runs. `PF_ATTN_BATCH=192` beats 384/128 at
    both contexts; `PF_CHUNK=4096` beats 2048/1024.
- Two GPU page faults occurred during the tuning experiments, both with the experimental
  `max_items_for(t) = NE + (t*NU + NE*15).div_ceil(128)` bound (FFN offsets shifted `+0x400`,
  60 extra no-op expert-GEMM items per MoE layer; no shader changes):
  - 128K 1024-binary, 02:49:53, early in `long` (first chunk): `READ_INVALID` from TCP at
    `0xffff8008a7aba000`/`...abb000`, `0xffff8007ba5fc000`/`...5fd000`,
    `0xffff80094ed4b000`, `0xffff8007a7df5000`; `comp_1.1.0` timeout, ring reset failed (MES
    SUSPEND/RESET failed), MODE1 reset at 02:50:01, VRAM lost; server returned HTTP 500 device lost.
  - 256K 1024-binary (fit chunk 960), 02:55:38, early in `long`: addresses
    `0xffff8008f8b67000`/`...68000`; `comp_1.2.0` timeout, ring reset succeeded, device wedged
    with no recovery needed.
  - Both faults: `GCVM_L2_PROTECTION_FAULT_STATUS=0x00601031`, TCP client id 8, MORE_FAULTS=1,
    WALKER_ERROR=0, PERMISSION_FAULTS=3, MAPPING_ERROR=0, RW=0; fault pages come in consecutive
    4 KiB pairs. Page alignment is consistent with a 512 B `coopMatLoad` B-tile crossing in the
    expert GEMM for layout offsets `0x900` (experimental) / `0x500` (committed) — requiring
    `pq % 64 = 48` at 128K, `32` at 256K — consistent with a bogus `items.first` but not proof.
  - Frequency: exact 1024 experimental binary 2 faults / 6 full launches (clean launches:
    `ab-pf-128k-1024a`, `ab-pf-128k-1024b2`, `pf-128k-1024-ref`, `exact-128k-1`); 2048/4096
    experimental binaries 0/6; committed Q8 5-seed baseline clean over ~2100 chunks;
    debug-instrumented build 0/16 shorter runs; host-validation build 0/5; poison test 0/2.
  - `NANO_PF_CHECK` (sync after gather + download/validate ids, counts, pair maps, items, wts
    invariants) passed on 5 fresh 128K `long` runs (stable hash `e2f58ee4d9fad3e4`); the exact
    1024 binary rerun clean; poison runs stable hash `f7cda5f17899a36d`.
  - Worst-case active items at t=1024 is 588 (512 experts + at most 76 extra), so committed
    `NE + (t*NU).div_ceil(128)` = 592 is safe; the experimental 652 is unnecessary. Audits found
    no buffer overlap, missing barrier, or OOB write in the prefill MoE/attention kernels.
    The `nano_attn_topk_b` radix path transition at position >= 2048 was audited without finding
    an OOB, but remains an unproven timing correlation.
  - Hardware note: the test card is an XFX Speedster MERC 310 RX 7900 XTX with a hardware BIOS
    switch whose position was not recorded. Current state: VBIOS `113-31XFSHAS1-H03`
    (2023-07-17), SCLK max 2526 MHz, MCLK 1249 MHz, no `pp_od_clk_voltage`, DPM `auto`; the
    journal only covers the current boot. If a page fault recurs, record the switch position,
    `vbios_version`, clocks, kernel journal/coredump and fault addresses, and try the other switch
    position before deep investigation. Do not spend more time on this unless it recurs.
  - Decision: revert the experimental `max_items_for` and all debug code; keep the saved patches
    `/tmp/opencode/nano-pf-check-work.patch` and `/tmp/opencode/nano-debug-work.patch`; proceed
    with `PF_CHUNK=4096`, `PF_ATTN_BATCH=192` and validate with normal builds.
- `PF_CHUNK=4096`, `PF_ATTN_BATCH=192` validation (normal build, reverted experimental bound,
  `--kv q8`, `NANO_HOST_LAYERS=10`):
  - `nano_prefill`: `prefill_vs_reference` argmax equal, KL 7.9e-3; continuation 4/4 argmax
    equal; `prefill_snapshot_restore` max logit diff 0; `prefill_two_chunks_vs_reference`
    (4122 tokens, 4096 + 26, test `CTX` raised to 8192) argmax equal, KL 2.2e-2.
  - `nano_e2e`: 16 generated tokens, 15/16 argmax equal, 1 near-tie (margin 0.0107), wrong 0,
    worst KL 3.3e-2.
  - `./check.sh --quick` (lint-lines, fmt, clippy, workspace tests) passes.
  - 5-seed server benchmarks (`--n 512`, temp 1.0, host layers 10, KV q8), medians vs Q8
    1024/384 baseline:
    - 128K: Reasoning prefill 1558.9 / 247 ms / decode 172.7 (baseline 1658.5 / 232 ms /
      169.9); Copy 2870.3 / 425 ms / 176.4 (2410.9 / 507 ms / 169.4); Code guide 3593.6 /
      5.12 s / 168.3 (2730.4 / 6.74 s / 162.5); Source code 3360.4 / 35.65 s / 160.4
      (2588.5 / 46.29 s / 155.5). Placement 21.7 GiB device + 2.8 GiB host, hot cache 5 layers,
      8 tensors, 187 slots/layer, 1034.3 MiB (baseline 22.4 + 2.1 GiB, 403.0 MiB).
    - 256K: Reasoning 1461.7 / 264 ms / 169.8 (1493.5 / 258 ms / 165.1); Copy 2705.6 /
      452 ms / 171.7 (2136.1 / 572 ms / 167.5); Code guide 3510.0 / 5.24 s / 163.2
      (2411.4 / 7.63 s / 159.3); Source code 3087.0 / 76.24 s / 148.1 (2242.1 / 104.97 s /
      145.7). Placement 20.9 GiB device + 3.6 GiB host, hot cache 9 layers, 11 tensors,
      145 slots/layer, 1029.7 MiB (baseline 21.4 + 3.1 GiB, 585.6 MiB).
    - Long-context prefill gains: +31.6% / +29.8% at 128K Code guide/Source code and
      +45.6% / +37.7% at 256K; short Reasoning prefill is -6.0% / -2.1% (larger arena reserves
      more host expert bytes for the single-chunk case). All 256K sampled hashes match the baseline; 128K Source code seeds 2
      and 3 diverge at temp 1.0 (other 38/40 rows match), with reference KL/argmax gates passing.
    - Clean across the full benchmark run (no GPU faults). README tables and speed card updated.

## Decode micro-optimizations (2026-12-21, 128K Q8 KV)

- Baseline for these A/Bs: `0c6e620` at 128K ctx, host layers 10, Q8 KV, 100 steps after 130
  warmup (hash `93c47d9202dec871`); interleaved A/B wall timing, ±0.03 ms noise. Model loaded via
  `LOAD_MMAP=1` from a btrfs reflink copy (`/home/samsepi0l/amd-engine/tmp-nano-model-reflink.gguf`):
  the original path started hanging in `folio_wait_bit_common` on the
  `blk.22.ffn_up_exps.weight` folio (`0x3d30c0`); `fadvise(DONTNEED)` did not clear it.
- Accepted:
  - `nano_attn_combine.comp`: constant-block (`CB=11`) prefetch of the 258-float partial rows plus
    shared exp weights (`sh_w`); 96 VGPRs / 1146 instr. 6.066/6.084/6.074 → 6.040/6.032/6.047
    ms/step, hash unchanged.
  - `nano_attn_score_w.comp`: 16 lanes per key (2 keys per warp, two key pairs per warp row), 8
    contiguous dims × 4 heads of q per lane in registers, 4-step xor partial reduction instead of
    four 32-lane `subgroupAdd`s, no early return (masked load/store); 72 VGPRs / 202 instr, no
    spills, full 16-byte lane loads (an 8-lane/key variant gave 96 VGPRs and half-used 32-byte
    sectors). 6.051/6.023/6.039 → 6.012 vs 6.003 ms/step over 7 interleaved reps (-0.04 to
    -0.05 ms vs baseline; timed kernel 56.0 → 53.7 µs/call), hash unchanged. FP reduction order
    changes (8-dim lane dot then 16-lane tree); selected tokens unchanged over 100 steps. The stage
    is near the ~960 GB/s HBM floor for 8 × 33.5 MB f16 indexer keys, hence the small gain.
  - Combined: ~6.07 → ~6.00 ms/step (~166.7 tok/s) at 128K.
- Rejected (reverted; hash unchanged where tested):
  - `mvr_iq_4096_fast.glsl` 128-thread single-stream rewrite (`rpg` 24/28): 6.05–6.06 vs
    6.04–6.09 ms, neutral.
  - Top-k mask-based `count`/`write` removing the `scan` dispatch: 6.035/6.008/6.059 vs
    6.038/6.014/6.050 ms, neutral.
  - Top-k `HIST_GRID` 96/64/48 vs 192: within noise; keep 192.
  - `nano_hc_update_read` gamma loads hoisted before the reduction barrier: neutral (6.044 vs
    6.044 ms mean).
  - `nano_moe_route` single-warp 10-pass max-extraction (16 keys/lane, no barriers or sort): hash
    identical but +0.18 ms (6.213–6.238 vs 6.023–6.065 ms); the serial shuffle chain is much slower
    than the 1024-thread radix select. Calibrates fixed per-dispatch cost at ~4–5 µs.
  - Global `Recorder::barrier` mask narrowing (dropping TRANSFER stage/access): not run; the L2
    write-back from `SHADER_STORAGE_WRITE` is unchanged and shader→transfer visibility would break.
  - GDN delta+norm fusion: not implemented; the gate `mv_q6_k` is issued barrier-less right after
    `gdn_delta` and overlaps it, so fusing delta+norm would serialize them for a ~3 µs dispatch
    saving (norm ~3 µs, delta ~6 µs per layer).
- Q8 indexer keys (`ikc`, 256 → 136 B/row, ~126 MB/step saved across 8 layers ≈ 0.13–0.15 ms) stay
  deferred per the Q8 KV assessment: the prefill WMMA score needs f16 inputs (would require
  dequant-to-LDS) and it can change top-k selections.

## Shipped baseline

- Nano model: `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS`.
- `mvr_iq_rpg` defaults `[32, 128, 32, 32]`; real-model A/B favours `rpg=32` for
  K=768 and K=4096.
- Hot routed shapes: K=768 IQ2_XXS (20 up layers) and K=4096 IQ2_XXS/IQ2_XS/IQ2_S/
  IQ1_S (down layers). K=2048/512 fast kernels are not hot on this model.
- Baseline 300-step decode: ~5.53–5.58 ms/step. Timed trace (`NANO_STEPS=20
  NANO_HOST_LAYERS=9 NANO_TIMED=1`): 5.756 ms total; K=768 XXS 0.388 ms ×20, K=768
  XS 0.133 ms ×8, K=4096 IQ1_S 0.276 ms ×13, K=4096 IQ2_S 0.229 ms ×9,
  K=4096 XXS 0.114 ms ×5, K=4096 XS 0.053 ms ×1.
- Baseline shaderstats (`mvr_iq*_fast`, rpg=32, x_div=1): 768 XXS 96 VGPRs / 16 waves /
  641 instr / 5120 B LDS; 768 XS 96/16/680/9216; 4096 IQ2_S 96/12/561/18432;
  4096 XXS 72/16/517/6144; 4096 XS 96/16/557/10240; 4096 IQ1_S 72/16/552/7168.
- `kernels/inc/mvr_iq_fast_common.glsl` is 399 lines against the 400-line limit.

## Rejected experiments (all reverted; token identity 84/84)

| Candidate | Result |
|---|---|
| IQ2 compact 2-bit shared LUT (packed grids + 256-entry f16 chunk table) | 5.61–5.65 vs base 5.54–5.56 ms/step (~1–1.6% slower); all IQ2 kernels slower, +25% instructions, lower LDS did not buy occupancy |
| K=768 pair X-sharing (RPG=64, two rows share X) | 5.61–5.62 vs base 5.53–5.56; 768 kernel trace 0.383→0.430 ms |
| K=768 shared-memory X caching | 5.60–5.63 vs base 5.55–5.58 |
| K=4096 `AHEAD=2` double-buffered raw-row prefetch | 5.586–5.601 vs base 5.567–5.580; all 4096 kernels slower in timed trace |
| 16-byte sign7 LUT (8-lane masks + parity folded, replaces two byte LUTs + bitCount) | 5.61–5.65 vs base 5.57–5.59; timed trace 5.89–6.06 ms |
| Branched 4-byte-aligned loads + even/odd row warp mapping | 5.59–5.62 vs base ~5.56; 768 instr 641→686, loads 84→78; branch splits `waitcnt` and adds exec-mask/VALU overhead |
| Branchless aligned u64 load (aligned-down `U64A4` + trailing halfword + funnel shift) | 5.56 vs base 5.56; 768 instr 641→666, loads 84→72; neutral |
| Branchless aligned u64 + u32 loads (u32 kept align-2 for IQ3_XXS) | 5.587 vs base 5.591; 4096 IQ2_S instr 561→582, IQ1_S 552→560; neutral |

Earlier rejected/reverted variants: 4096 512-thread workgroup, global LUT direct loads,
64-lane-per-row 4096, ALU sign masks, 16-byte LDS sign-table entries, radix-select
thread variants, and K=768 shared X / pair sharing. Do not port sxiii's rejected
`MVR_DEDUP`/`rpg128`/`wave64` retune, R3 tree-spec, or int8-dot IQ decode for RDNA3
single-token use.

## Compiler/hardware observations

- IQ2 block sizes (66/74/82 B) and IQ1_S block size (50 B) are 2 mod 4; K=768 row
  bytes (3 blocks) are also 2 mod 4. LLVM legalizes align-2 `uvec2` loads into four
  16-bit loads and align-2 32-bit loads into two 16-bit loads.
- Occupancy on the fast IQ kernels is VGPR/LDS-capped at 12–16 waves. Shrinking LDS
  tables (IQ2 compact LUT) or replacing loads added instructions with no occupancy win.
- The baseline 4-row K=768 mapping keeps consecutive rows in a warp; the even/odd row
  mapping was only for branch-uniform alignment and hurt locality, so keep the
  original mapping.

## Resume notes

- Validation for accepted kernel changes: 84-step greedy token identity vs
  `/tmp/opencode/dump_base.txt`, `NANO_GEN=6 NANO_HOST_LAYERS=9 cargo test -p engine
  --release --test nano_e2e -- --ignored --nocapture --test-threads=1 --exact
  greedy_vs_reference`, `./check.sh --quick`, `tools/lint-lines.sh`, `cargo fmt --all
  --check`, clippy, and interleaved 300-step real-model A/B timing.
- Profile harness source is kept at `/tmp/opencode/nano_profile_tmp.keep.rs`; copy it
  to `crates/engine/examples/nano_profile_tmp.rs`, build, then remove it before commit.
  Baseline binary: `/tmp/opencode/nano_profile_final2`.
- `NANO_DUMP=1` is slow (~200 ms/step) and only for token identity; non-timed
  `NANO_STEPS=300 NANO_HOST_LAYERS=9` is authoritative for A/B timing; `NANO_TIMED=1`
  serializes dispatches for relative per-kernel traces.
- If continuing Nano decode, target VALU/instruction count or launch/latency hiding
  rather than further LUT/LDS or alignment-load rewrites. Otherwise pick up the Qwen4
  follow-ups in `docs/qwen4-future-work.md`.
