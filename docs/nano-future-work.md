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
- Prefill attention runs in 384-token sub-batches (`PF_ATTN_BATCH`) for score / top-k / sparse
  WMMA; the score buffer is `PF_ATTN_BATCH * ctx * 4` bytes instead of `PF_CHUNK * ctx * 4`
  (192 MiB vs 512 MiB at 128K). `nano_attn_score_wmma.comp` early-returns workgroups past the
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
