# Qwen4 future work — research notes (2026-12-20)

Read-only survey of upstream `Maggus407/Crimson` (formerly `AMD-Engine`), active forks,
and llama.cpp Vulkan PRs. Scope: `mad-chonk-qwen4` (Qwen4-35B-A3B); Nano IQ fast-kernel
work is tracked in `docs/nano-future-work.md`. Validate every item against the matching precision gate before
shipping.

## Q8 KV default and Crimson prefill parity (2026-12-22)

- Crimson's ~6,463/6,637 tok/s Code guide (19,505 tokens, 256K) runs UD-IQ4_XS with
  Q8 K/V and `--kv-hot 61440`. Our Q8 cache selects the paired WMMA prefill attention
  path (`pf_attn_pair`), while F16 uses the scalar `attn_sparse` path.
- 5-seed `long` prefill medians on RX 7900 XTX, `--ctx 262144 --prefill f16`:
  Swift IQ3_XXS F16 KV 6,003; Swift IQ3_XXS Q8 KV 6,690; UD-IQ4_XS Q8 KV full
  6,501 and Q8 KV + `KV_HOT=61440` 6,562. IQ4_XS is slightly slower than Swift on
  our engine, so the quant is not the speed difference.
- Switched the `mad-chonk-qwen4` production default back to `--kv q8`; refreshed the
  README 5-seed 128K/256K tables and the stock llama.cpp HIP Q8_0 KV baseline.

## 512K context work (2026-12-23)

- Extended contexts (`--ctx 524288`) reject a declared `max_tokens` beyond the room left instead of
  clamping it; ordinary contexts keep best-effort clamping.
- Tiered Q8 KV at `--ctx 524288` keeps 3/8 of the context in the ring (196,608 cells instead of
  90,112). Paired single-seed `long250k` probes (249,978 tokens, n=64, UD-IQ4_XS) went from
  5,856 to 6,215 tok/s prefill (+6.1%) and 277.4 to 279.6 tok/s decode; device usage was
  23,579 MiB with 939 MiB free, and Swift IQ3_XXS still fits the full KV untiered.
- Deferred to next session: compact prefill `c9f0408`, expert replica `c3aa9d1` (all expert layers
  fit on the card at 512K, so there are no host-spilled experts to replicate), and 1M windows.

## Upstream commits worth revisiting

### 512K/1M decode: reuse prefill memory for routed experts (`c3aa9d1b2`, 2026-12-20)

- Reuses idle prefill scratch during decode for a fixed replica of 472 hot routed experts
  from 7–9 host-spilled leading layers (Qwen4 IQ4_XS gate/up, Q4_K down).
- Adds `EKAddresses` pointer tables and `ek_mvr_iq4_xs` / `ek_mvr_q4_k` variants of the
  walk kernels; restores original addresses before the next bulk prefill.
- Eligibility: RX 7900 XTX, ctx 524288/1048576, Q8 KV, one sequence, MTP depth 2,
  7–9 host layers; `CRIMSON_EK=fixed` disables it.
- Same-build XTX result (Qwen4 UD-IQ4_XS, Q8 KV, spec 2, 512 output):
  500K 143.7 → 186.3 tok/s (+29.3%), 1M 120.7 → 164.5 tok/s (+27.7%); 10/10 pairs had
  matching token IDs and speculative decisions.
- Depends on the unported 512K/1M windows in `2efa83ca`; our server already accepts `--ctx 524288`
  and tiers KV automatically for IQ4_XS, but has no `decode/replica.rs` or `matvec/replica.rs`.
  All 40 expert layers fit on the card at 512K (Swift untiered, IQ4_XS tiered), so there are no
  host-spilled experts to replicate. Qwen4-only.

### 512K/1M windows and XTX prefill batching rework (`2efa83ca`, 2026-12-19)

- Adds opt-in 524288/1048576 single-sequence Q8 windows and preflight memory/output checks;
  reworks prefill batching around `prefill/batch.rs`, `batch/*.rs`, `rf.rs`, `sweep.rs`,
  and `xtx.rs`; enables V7 F16 prefill on XTX when the full batch fits.
- Measured on 16K prompts: prefill +17.6–18.4%, decode neutral (−0.30…+0.42%).
- Our tree already has FoxesRCool1 PR #17 commits (`2d2d90e5`, `552e1667`) and
  `b71a3ec0` model-type expansion, but not the later batch/RF/sweep/XTX rework. Overlaps
  our existing batch code; not a clean cherry-pick. Prerequisite for `c3aa9d1b2`.
- Ported the self-contained production pieces in 2026-12-22: `pf_xtx_gdn_conv_gate` /
  `norm_pack` / `pair`, `pf_xtx_hc_register`, `attn_prep` parallel pooling (grid 24 prefill,
  grid 3 MTP), and `PF_GEMM_AHEAD=2` in the XTX preset (`PF_XTX_PREFILL=0` disables).
  Prefill logits are bit-identical to the old path; 5-seed README medians gained 6–12%
  prefill, decode unchanged.

### Solo decode and CopyPolicy (`92fec1e`, 2026-12-19)

- Adds adaptive solo decode, a 12-column wide verify mode and `CopyPolicy`: on an
  Answer-region suffix proposal with `min_k = 8`, replace a short recent match with a
  longer verbatim prompt match when the last committed output has a unique 12-token
  prompt anchor and more shared left context (up to 64 tokens).
- Ported `CopyPolicy` and `SuffixIndex::matched_left` on 2026-12-22 (default on;
  `AMD_ENGINE_COPY_POLICY=0` disables; no 32K prompt cap). 5-seed A/B: neutral decode on
  copy/qwen-toolcall/qwen-patch/qwen-memory at 512 output tokens (no extended matches,
  identical texts) and on copy at 4096 output tokens (3 extended matches, +6 accepted
  drafts, 414.3 vs 414.6 tok/s).
- Skipped server `auto_solo` / `full_two` Recent machinery: our adaptive EMA/DFlash2
  router and 12-column window already cover depth selection.

### Pre-upload VRAM check and RX 7900 XT sparse eligibility (`25f1136e`, 2026-12-19)

- Adds a pre-upload VRAM budget check for decoder/KV/prefill allocations and shared
  per-sequence accounting; the RX 7900 XT sparse part is not for XTX.
- Potentially useful for tight-memory Qwen4 long-context loads if we hit `OutOfBudget`;
  not a kernel-speed change.

### Skeleton column-parity fix (`12b4a82d1`, 2026-12-14)

- Adds `kernels/inc/ordered_sum.glsl` and single-column-unroll constraints so skeleton
  matvec columns sum in the same order (upstream issue #13, F32/BF16/Q8_0 parity; Q4_K
  still had ~1e-6 column differences reported). Our tree lacks `ordered_sum.glsl`.
- Relevant to MVD/Q4_K column-parity tracking, not to IQ fast decode kernels.

## Fork findings

### sxiii/MAD-Engine: useful negative results

- Routed-expert `MVR_DEDUP=1 MVR_RPG_Q4K=128 MV_WAVE=64` retune was rejected at the
  endpoint: bit-exact but slower in all four endpoint cells; global `MV_WAVE=64` also
  added 109–132 µs/round to `mv_q8_0`.
- Hot-expert cross-layer O2 warming closed: 99.7 of 256 experts active per layer on
  average, neighbour-layer Jaccard only 0.016–0.143, expert bytes explain only 6.8–15.1%
  of round time. Persistent same-layer cache reuse was not refuted.
- R3 tree-spec closed default-off (parity failures on long rows; −3.6% to −10.2% decode).
- `mvd8` `(8,128)` with wave64 retune is already ported (`cf5addd`).

### arjeousski/AMD-XTX-Qwen4-Engine: MoE expert-cache stack

Unmerged, squashed snapshot (`f903f792a`, Dec 17), focused on RX 7900 XT 20 GiB:
aged-LFU device/BAR cache (`moe_cache.rs`), pointer-table walk-kernel support
(`WPtrBuf` / `addr_tab`), prefill ring-keep, static/dynamic pinning, device-side owner
map. Reported 7900 XT results:

- `MOE_RING_KEEP=1`: misses −48% deep run, text identical.
- `MOE_SEM_FINE`: prefill chunk wall −5.5% / −4.1% at 79K / 250K.
- `MOE_STATIC_PIN=1`: misses −22.4%, steady DMA 517→398 MiB, decode +1.5–5.2%.
- `MOE_DYNAMIC_PIN=1`: misses −12% live, decode +0.2–0.9%.
- `MOE_SCRATCH_POOL=1`: extends pool over idle prefill scratch, perf tie.

Good design reference for host-spilled Qwen4 experts and our hot-cache work; too large
and model/layout-specific for a direct port.

### luochenyi2025/AMD-Engine-7900XTX: MTP `hnorm` full-width patch (rejected)

- Patch changes `kernels/mtp_in.comp` to compute the hidden-state RMSNorm over the full 8192
  width (4 streams × 2048) instead of per-stream 2048, while multiplying each stream by its own
  `hnorm[2048*s..]`. That contradicts the reference (`crates/reference/src/mtp.rs`: per-stream
  `rms_norm` over `h[o..o+2048]`) and changes draft input math, so it can only alter MTP
  acceptance; it cannot change trunk logits or explain a prefill gain. The patch also leaves
  `pf_mtp_in.comp` (the batched prefill/draft-cache path) per-stream, so on our tree it would
  make the decode and prefill MTP paths disagree.
- The fork later retracted the "−23% wall time" attribution and its pre-fix baseline was
  unarchived; the remaining "+16.5% prefill" is a single unpaired 6,040-token case. Keep our
  per-stream `mtp_in.comp`: `mtp_vs_reference` matches the CPU oracle (43/43 greedy picks,
  worst rel-L2 6.2e-6 logits / 7.5e-6 h_out on draft chain).
- Same fork: Mesa 26.3.2 `libvulkan_radeon.so` gave +5.3–8.1% decode (system-level, not
  engine source); `PF_GEMM_AHEAD=4` regressed decode −1.7% (VGPR 48→96, occupancy halved).

### zubenelakrab / FoxesRCool1 / jarojarojaro-jaro

- zubenelakrab unchanged since Dec 16; all 34 exclusive commits already in our tree.
- FoxesRCool1 PR #17 already ported.
- jarojarojaro-jaro now works on unrelated llama.cpp Qwen4/Glimmer recipes; no new
  AMD-Engine kernel work.

## llama.cpp Vulkan findings relevant to Qwen4

- **#34096 (merged Dec 16)** adds IQ1/IQ2 int8 unpack/dot code in generic `mul_mmq`.
  RDNA3 int8 coopmat (`mul_mmq_cm1`) still excludes IQ1/IQ2; extending cm1 would also
  require an int8 activation-quantization path and a precision gate. Prefill opportunity,
  not a direct port.
- **#34121 (open)** IQ2 integer-dot MMVQ (`dotPacked4x8EXT`): +21–25% tg128 on RTX 3090,
  but forced-MMVQ was ~7% slower on RDNA3 decode (RX 7600 XT) and regressed on RX 6800 XT.
  Do not replace the f16-LUT decode path with int8 dot without new RDNA3 evidence.
- **#32919 (open)** RDNA3/4 coopmat load-only A prefetch: +1.7–7.1% prefill on RX 7900 XTX
  including IQ4_XS. Compare with our `gemm_exp.glsl` `W16_RAW` / `WAHEAD` path and check
  which IQ prefill decoders lack it (e.g. IQ1_S vs IQ2_XS).
- **#34984 / #34968 (open)** in-graph Vulkan MoE-cache ops (`cache_assign/fill/book`):
  RX 7800 XT RADV decode −41% (MTP −23%) when experts spill. Relevant if Qwen4 host
  lookup/refill sync shows up on the critical path.
- **#35221 (open)** K=256 Q4_K 4-rows-per-WG: +1.1% Qwen4 UD-IQ2_XXS tg128 from 82
  hyper-connection up projections; check our K=256 Q4_K lane fill (`mvd_q4_k` or skeleton).
- **#35307 (merged Dec 20)** CUDA IQ2_S on-load repack to q8_0 blocks for MMQ: +7–15%
  pp2048 at batch 64–512 with negligible KLD; possible prefill-only idea if VRAM allows.
- **osahum/llama.cpp-rdna3** F16D coopmat prefill (82–93 TFLOPS on XTX): half-superblock
  prefetch, tile table, and IQ4_XS/IQ4_NL pair-LUT. Compare with our WMMA prefill.
- **#33207 / #34352 / #35000** validate current choices on RDNA3: keep the sign-mask LUT;
  avoid small-TPB IQ4_NL changes and larger workgroups for quantized types.

## Suggested order for Qwen4 work

1. ~~Validate the `mtp_in.comp` full-width RMSNorm patch~~ — rejected (above).
2. K=256 Q4_K/Q5_K HC up projections: shipped `POS=16` (64 rows per workgroup) for the
   generic `hc_up` kernel; Q6_K already had POS 16, Q8_0 has the opt-in fast kernel.
3. IQ1_M expert prefill WAHEAD prefetch: shipped bit-identical `w16_fetch`/`w16_from`
   (64-bit loads) and enabled the WAHEAD specialization constant for `gemm_exp_iq1_m`.
   Swift has only one IQ1_M layer, so endpoint prefill is unchanged within noise; models
   with many IQ1_M layers benefit when `PF_EXP_WAHEAD=1` is enabled.
4. Compare remaining IQ prefill decoders against `#32919` prefetch and `osahum` F16D patterns.
5. If long context (384K–1M) becomes a goal, port `2efa83ca` windows/batching first, then
   evaluate `c3aa9d1b2` expert replicas or an arjeousski-style dynamic cache.
6. Check whether Qwen4 host-side MoE bookkeeping warrants in-graph cache ops (`#34984`).
