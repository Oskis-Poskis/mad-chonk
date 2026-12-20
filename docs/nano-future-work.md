# Nano future work — kernel notes (2026-12-20)

Status: paused with no accepted kernel changes this round. Working tree is clean at
`c22bbaa`; the shipped kernel baseline is `23bf764` (4-row K=768 kernel + RPG/X_DIV
specialization) plus the IQ1_S compact shared LUT in `5242599`.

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
