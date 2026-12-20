# 06 — Mistral 5 Nano (NemoChonk 95B-A7B) port plan (branch `nano-20261219`)

Written 2026-12-19 from the GGUF headers (GSQ-RCO IQ2_XXS, unsloth MTP Q8_0) and llama.cpp master
`src/models/nemochonk.cpp` (commit 80ca635e1 + 3ea58b123, MIT).

## Model facts (GGUF arch `nemochonk`)

| Field | Value |
| --- | --- |
| blocks | 40 trunk (+ block 40 = MTP, separate GGUF) |
| n_embd | 3072 |
| vocab | 262,144 (tekken BPE; bos 1, eos 2, pad 11) |
| context | 1,048,576 |
| attention layers | 3, 7, 12, 17, 22, 27, 32, 36 (8) — 16 q heads, **1 KV head**, head_dim 256, **NoPE** (no rope in llama.cpp's graph) |
| sparse indexer | 4 heads × 128, LayerNorm (eps 1e-6) with bias, top-k 2048 **tokens**, lightning indexer `Σ_h w_h · relu(q_h · k)` |
| GDN layers | the other 32: groups 24, state 128, dt_rank 24, inner 1536 (per-head v = 64), conv 4, **householder r = 3** |
| FFN layers | MoE on 28 layers (512 experts, top-10, pub=4096, latent 768, relu² experts, shared expert 4096, routed RMSNorm 768, expert scale 3.16, bias in **score** space, sigmoid gating) |
| dense FFN layers | 0, 1, 38, 39 (ff 12288, relu²) |
| no-FFN layers | 2, 6, 11, 16, 21, 26, 31, 35 |
| hyper-connections | **3 streams**: read [3], write [3], mix [3×3]; MoE layers have a second read `hc_moe_read` with `ffn_pre_exp_norm` |
| PLE/engram | none |
| MTP | separate GGUF block 40: attention + MoE + nextn.{eh_proj [6144→3072], enorm, hnorm, shared_head_norm}; unsloth Q8_0 file has MXFP4 experts, BF16 one is plain |

GGUF tensors (GSQ-RCO IQ2_XXS): dense Q5_K/Q6_K/Q8_0/F16/F32, experts IQ2_XXS/IQ2_XS/IQ3_XXS.
The UD-IQ2_XXS quant (24.90 GiB, 1.35 GiB smaller) swaps some expert down stacks to IQ1_S/IQ2_S/IQ2_XS and
up stacks to IQ2_XS/IQ2_XXS, dense tensors to Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS, and `hc_*_mix` to F32; IQ1_S is
now in `quant` (bit-exact vs ggml).

## Forward (llama.cpp `nemochonk.cpp`)

- streams[3][3072] = repeat(embed)
- per layer: `cur = rmsnorm(read(hc_attn_read, streams), attn_norm)` → mixer → `streams = mix·streams + write ⊗ cur`
  - GDN: conv1d+silu over 16,896 channels [q 3072 | k 9216 (r groups of h·d) | v 4608 (r groups of h·v)]; L2-norm q/k pieces;
    `g = softplus(alpha + dt_bias)·a`; beta = sigmoid; 3-step householder delta-net (`ggml_gated_delta_net_ext`, q left-padded,
    g repeated, read last step); `· silu(gate)`; RMSNorm per head on v=64 · ssm_norm; `wo`.
  - attention: q,k,v projections (no rope, no qk norm) + indexer mask; `wo`.
  - FFN (if `ffn_norm`): `cur = rmsnorm(read(hc_ffn_read, streams), ffn_norm)`; MoE layers also
    `shortcut = rmsnorm(read(hc_moe_read, streams), ffn_pre_exp_norm)`.
    - MoE: logits = gate_inp·shortcut (512); latent = latent_down·shortcut (768); experts(relu², up/down, top-10 of 512,
      bias in score space, weights norm, ×3.16, sigmoid); latent = rmsnorm(latent, routed_norm); out = shared(relu², up/down, 4096) + latent_up·latent
    - dense: relu²(up(x)) → down.
    - `streams = mix·streams + write ⊗ cur`
- final: `x = rmsnorm(read(hc_head_read, streams), output_norm)`; logits = output·x.
- MTP: `x = eh_proj·[rmsnorm(e, enorm) | rmsnorm(h, hnorm)]`; `res = x + attn(rmsnorm(x, attn_norm))`;
  `cur = res + moe(rmsnorm(res, ffn_norm), rmsnorm(x, ffn_pre_exp_norm))`; hidden = rmsnorm(cur, shared_head_norm); logits = output·hidden.

## Memory (GSQ-RCO IQ2_XXS = 26.25 GiB)

dense+shared+head 3.57 GiB + 28 MoE layers × 0.81 GiB experts. 24.9 (UD) / 26.25 (GSQ) > 22 GiB budget:
the `load_experts` host-streaming path must carry ~4–6 layers' experts (or build a smaller quant later).

## Phases

- **N1 model layer** (done, `a9073bd`): `model::nano` — `NanoConfig`, `NanoWeights`, `NanoLayer`, `NanoMtp` views + tests.
- **N2 CPU reference** (done, `11f6ce3`): `crates/reference/src/nano.rs` validated against llama.cpp CPU. Trunk:
  logits KL 0.0038 (argmax matches), MoE exact (~1e-7), attention reproduced via the flash_attn f16-dot path
  (~1.2e-5/layer floor, compounding to ~3-5e-2 at depth). MTP head (block 40, MXFP4 experts): logits KL ~0,
  kqv 1.6e-5, probs 2.7e-7, weights 4e-7, draft chain exact. Catch-up pairing: token k is fed the target hidden
  of position k-1 (zeros at k=0). Adds MXFP4 (ggml type 39) to gguf/quant and the `nano-mtp-dump` oracle.
- **N3 GPU decode**: reuse `matvec`/`gemm` skeletons for all projections; new structural kernels for HC×3, GDN r=3
  (groups 24, v 64), sparse attention (16:1, top-2048 token indexer), MoE 512/top-10 latent, dense relu², RMSNorm.
  Then prefill, MTP draft (separate GGUF; MXFP4 or BF16), tekken tokenizer + Mistral-v15 template, server route, host-expert placement.
  Host-expert placement is a footprint fix, not a pass-count fix: ~24 GiB of experts cannot fit a 24 GiB card beside
  prod's 22.3 GiB, so ~4–6 layers' experts stream from host RAM. Qwen4's ngram-in-RAM trick does not transfer as a
  speculation win (Nano's problem is footprint, not pass count), but it maps as a **prefetch oracle**: an ngram draft
  over repeated prompt spans predicts the next few tokens, so their top-10-of-512 routing is known ahead; pull those
  expert blocks host→VRAM over PCIe during the current token's compute to hide the transfer. Speculation in RAM +
  speculative expert staging.
- **N4 tuning**: spec window/verify, DFlash2 not applicable (no NemoChonk drafter built into crimson).

## Reused from crimson

`gpu` (Vulkan layer, kernel registry), `quant`, `gguf`, `engine::matvec` + `engine::gemm` (shape-generic),
`engine::sample`, `server` framework, `template` (minijinja).

## Progress (branch `nano-20261219`)

- N1 (`a9073bd`), N2 (`64cd3a3`): model layer, CPU reference + llama.cpp parity.
- N3 GPU decode (`0d8b1c6`, parity `d58fc7b`): `nano_e2e` 16/16 argmax, worst KL 3.5e-10; selection path
  (nkv > 2048) parity `4322b19` (nano_attn_topk sign + placement fixes, KL 5.5e-6 on a 2049-token prompt).
- N3 tokenizer (`6e4bb45`): tekken-num3 pre-tokenizer (llama.cpp regex engine port) + add_bos; parity on
  42 cases vs `nano-tok` (`tests/vs_nano.rs`).
- N3 prefill: `engine::nano::prefill` — `NanoDecoder::prefill(embs, pos0)`, chunks of 1024 tokens: f16 GEMMs
  for dense products, grouped expert GEMMs (512 experts, top-10, latent 768), batched elementwise kernels
  (`nano_*_b`), batched GDN (persistent delta kernel, state in registers) and attention kernels (batched
  prep/score/topk, fused sparse + online-softmax combine with 4-thread-per-token score dots), and an
  overlapped scratch layout (`prefill/layout.rs`). `tests/nano_prefill.rs`: 21-token prompt KL 8.7e-5 +
  4 decode continuation steps match the oracle; 1032-token (2 chunks) KL 1.6e-3. Prefill speed (5406-token
  prompt): 507 tok/s before → 1621 tok/s with `--host-expert-layers 9 --ctx 32768` (3.34 s, 1.66 GiB VRAM
  free after prefill) or 1575 tok/s with host layers 10 at ctx 65536 (1.0 GiB free); 8 host layers does
  not leave room for the decoder allocations. KV cache is already in VRAM (`Heap::Device`, ~10,240 B/token
  across the 8 attention layers: 320 MiB at 32k ctx, 640 MiB at 64k).
- N3 prefill tuning (on top of `5265fbd`): sparse attention fused kernel with 8 q heads per workgroup
  (`nano_attn_sparse_h8.comp`, one KV read per group; 176 → 38 ms/chunk), indexer score rewritten with
  shared iq staging and 4 head dots per thread (57 → 24 ms), GDN delta persistent at 2 rows/wave
  (64 → 35 ms), activations packed once per projection group (`pack_act`/`dense_packed`), expert GEMM
  AHEAD=4 (`&[0,4,0]`), dense GEMM AHEAD=4. Warm 5406-token prompt: 3337 → 2408 ms, 1620 → 2245 tok/s
  (`--host-expert-layers 9 --ctx 32768`); cold-first-request 2417 ms (2236 tok/s) with no lazy pipeline
  compile penalty. Parity unchanged: 21-token KL 8.66e-5, snapshot restore bit-identical, 2-chunk KL 1.57e-3.
- N3 prefill + VRAM (on top of `b201a12`): fused expert up-GEMM epilogue (`inc/gemm_exp_r2p.glsl`, six
  `gemm_exp_r2p_*.comp` wrappers): relu² `(16·tanh(x/16))²` and packed-f16 output are written straight
  from the shared-memory accumulator tile (the weight LDS is reused; a subgroup barrier follows
  `coopMatStore`), removing the separate relu² + pack16 dispatches and the f32 expert buffer; expert
  kernels split into `exp_up` (AHEAD=4, `&[4]`) and `exp_down` (`&[0,4,0]`). FFN arena overlay: `eh16`
  overlays the dense `mm`/`mh` (unused in MoE layers), and `x16p` overlays `eys` + the late MoE buffers
  by lifetime; GDN `qn`/`kn` are L2-normalized in place inside `conv` (delta_b strides `GDN_CH/4`) and
  `gy` overwrites `go`. Prefill arena 698.8 → 390.3 MB (mixer 214.7, FFN 226.7). Decode scratch now
  shares one per-layer block across all 40 layers (`layer_scratch_bytes`/`bump_layer`), saving 24.96 MB;
  hl9 ctx32768 post-request VRAM is 24.83 GB used / 923 MB free (arena request 1.15 → 0.82 GB). Warm
  5406-token prompt (hl9 ctx32768): 2408 → 2188 ms, 2245 → 2470 tok/s. Parity: 21-token KL 1.00e-5,
  two-chunk (1032) KL 4.21e-3, snapshot restore bit-identical (max diff 0), long-context (2100) KL 3.4e-6.
  hl8 does not fit on the GSQ file at `PF_CHUNK=1024` under the 256 MiB `DEVICE_KEEP` check (needs
  0.613 GiB, free 0.429 GiB); the smaller UD-IQ2_XXS file (supported below) does fit at hl8/hl7.
- N3 decode tuning: fast rows-walking IQ kernels for the Nano expert shapes — K=768 (`mvr_iq2_xxs_768_fast`,
  `mvr_iq2_xs_768_fast`, `mvr_iq3_xxs_768_fast`, 32 lanes/row, 24 active) and K=4096
  (`mvr_iq2_xxs_4096_fast`, 128 lanes/row, 2 streams), sharing `inc/mvr_iq_fast_common.glsl`; enabled for
  Nano shapes by default (`AMD_ENGINE_MVR_IQ_NANO=0` disables; `MVR_IQ_RPG_768/4096` tune rows/workgroup).
  `nano_hc_read` 256 → 1024 threads (0.68 → 0.40 ms/step), `nano_gdn_delta` grid [4,24] → [32,24]
  (0.41 → 0.17 ms). Expert matvec time 4.32 → 3.81 ms/step, average step 10.40 → 9.70 ms; server decode
  200 tokens hl9: 98.6 → 105.5 tok/s. Decode e2e 16/16 argmax, worst KL 1.4e-9; MTP KL 2.3e-12 (hl16).
- N3 UD-IQ2_XXS support: `quant::deq_iq1_s` (bit-exact vs ggml: 13 tensors / 638,976 values; every UD
  type bit-exact), IQ1_S in generic `matvec` and prefill GEMMs (`inc/w16_iq1_s.glsl`, `inc/unit_iq1_s.glsl`,
  `mv_iq1_s.comp`, `gemm_exp_iq1_s.comp`, `gemm_exp_r2p_iq1_s.comp`), IQ1_S grid access from the packed
  2-bit table (`IQ1S_GRID_GPU_OFFSET`) and fast rows kernels for K=4096 (`mvr_iq1_s_4096_fast`,
  `mvr_iq2_s_4096_fast`, `mvr_iq2_xs_4096_fast`; IQ1_S decoder kind 6 uses a 32 KB shared f16 LUT plus
  delta/sum-x correction). F32 `hc_*_mix` via spec constant `MIX_F32` in `nano_hc_write`/`nano_hc_write_b`
  (F16 default unchanged; `NanoHcW::mix_f32` from the tensor type). UD parity at hl16 prefill tests /
  hl9 e2e: 21-token KL 1.23e-4, two-chunk (1032) KL 2.70e-3, snapshot bit-identical, e2e 16/16 argmax
  worst KL 1.8e-9, long-context (2100 prompt, 4 generated) argmax equal KL 1.1e-4, MTP worst KL 3.3e-10; generic rows fallback (`AMD_ENGINE_MVR_IQ_NANO=0`) e2e worst
  KL 1.1e-9. Benchmarks (`--ctx 32768`): hl9 decode 200 tokens 107.6 tok/s, warm 5406-token prefill
  2166 ms / 2496 tok/s (GSQ hl9: 105.5 tok/s, 2188 ms / 2470 tok/s). UD fits lower host-layer counts:
  hl8 post-request 24.32 GB used / 1.44 GB free, decode 115.0 tok/s, warm prefill 2096 ms / 2579 tok/s;
  hl7 post-request 25.10 GB used / 0.66 GB free, decode 122.4 tok/s, warm prefill 2047 ms / 2641 tok/s
  (max at `PF_CHUNK=1024` under the 256 MiB `DEVICE_KEEP` check; hl6 does not fit).
- N3 Nano placement + dynamic prefill chunk: `engine::nano::load_weights` (Nano server and tests)
  skips the unused `token_embd.weight` GPU/BAR copy (432 MiB; host rows are decoded from the mmap)
  and selects routed expert tensors for host memory by exact subset sum on the common tensor-byte
  GCD (`select_host`, DP over trunk blocks and unit sums) within the `--host-expert-layers` block
  cap, reserving decoder state + full prefill arena. On UD `--ctx 32768` this hosts **1.55 GiB**
  instead of 2.32 GiB at hl7 (4 expert tensors instead of the first blocks' up/down stacks). The
  prefill arena is now parameterised by chunk size (`NanoPrefill` chunk ≤ `PF_CHUNK`); `prefill_chunk()`
  picks the largest multiple of 64 fitting the device heap with `DEVICE_KEEP` (1024 → 64 fallback,
  exercised at chunk 128 on 300 tokens). Per-kernel decode profile (UD hl9, timed step 7.89 ms):
  dense matvecs 3.92 ms (`mv_q5_k` 1.69, `mv_q4_k` 1.03 incl. LM head, `mv_q8_0` 0.55, `mv_f32`
  0.32, `mv_q6_k` 0.29), expert matvecs 2.17 ms (2.71 ms at hl7), `nano_hc_read` 0.37, `nano_hc_write`
  0.09, `nano_gdn_*` 0.65, attention kernels 0.44, `nano_moe_route` 0.18, `nano_rmsnorm`/relu2/add/
  combine ~0.23, sampler ~0.03. Server benchmark (UD hl9 ctx32768): decode 200 tokens **132.4 tok/s**
  (was 107.6), warm 5406-token prefill **1973 ms / 2740 tok/s** (was 2166 ms / 2496), post-request
  free 267 MB with 1.55 GiB host. UD parity unchanged: e2e 16/16 worst KL 1.8e-9, prefill 21-token
  KL 1.23e-4, MTP worst KL 3.3e-10; GSQ e2e 16/16 worst KL 6.9e-10.
- N3 decode kernel pass (fusions + vectorization + position-sized attention grids): fused
  `nano_hc_read2` (two HC reads of the same residual), `nano_moe_combine_rmsnorm` (MoE combine +
  routed RMSNorm), `nano_add_hc_write` (shared-expert add + HC write, f32/f16 mix), fused
  `nano_gdn_conv_prep` (conv + SiLU + q/k/v prep, removing the `conv` scratch buffer and the
  `moe_out`/`out` scratch buffers), and `nano_q8_multi` (Q8_0 beta+alpha and attention k/v/indexer-k
  in one dispatch with the generic row/unit order). `nano_hc_read`/`nano_hc_read2` are 768-thread
  vec4 kernels; `nano_moe_route` uses a 1024-thread 3-pass radix select over the score keys plus an
  insertion sort of the 10 selected experts; `nano_attn_score` and `nano_attn_sparse` load QK weights
  as vec4/uvec2 (same accumulation order), sparse phase 3 unrolls 4 selected tokens, and empty chunks
  exit early (combine skips empty partials). The decode command records position-sized attention
  grids: score groups `ceil((pos+1)/256)` and sparse chunks `ceil(min(pos+1, 2048)/64)` are
  re-recorded only when a bucket grows (compact partial stride = active chunks). `default_lpr` caps
  Q4_K at 8 lanes/row when units are not a multiple of 32 (K=3072: attn_k 1031 -> 896 us/step).
  Profile (UD hl9, pos ~9 / pos ~230): timed step 7.89 ms -> **7.15 / 7.16 ms**; attention kernels
  `nano_attn_score` 0.22 -> 0.047 ms, `nano_attn_sparse` 0.15 -> 0.064 ms (pos 230: 0.31 -> 0.087);
  `nano_hc_read`+`nano_hc_read2` 0.49 -> 0.22 ms; `nano_gdn_norm` unchanged ~0.14 ms; new
  `nano_moe_combine_rmsnorm` 0.056 ms (old combine+rmsnorm ~0.12). Server benchmark (UD hl9 ctx32768):
  decode 200 tokens **144.2 tok/s** (was 132.4), warm 5406-token prefill **1969.8 ms / 2744.5 tok/s**.
  Parity: UD e2e 16/16 worst KL 5.1e-10, GSQ e2e 16/16 worst KL 2.5e-10, MTP worst KL 3.34e-10;
  prefill 21-token KL 1.23e-4, two-chunk 2.70e-3, snapshot max diff 0.
- N3 long-context attention + prefill-layout pass: `nano_attn_score_w` scans indexer keys
  warp-per-key (grid = next 256-position bucket / 8 workgroups, coalesced f16 loads, subgroup dots of
  the four indexer heads); `nano_attn_topk` uses coalesced strided radix-histogram passes and, for
  8193..=32768 keys, a warp-per-round final selection (coalesced loads, ascending tie order without
  block barriers; old block path kept for <=8192 and >32768 keys; `topk_select` cases extended to
  40000 keys and 12000-key ties). `nano_attn_sparse_h4` shares K/V loads across four query heads per
  workgroup for `nchunks >= 16`; short contexts keep the per-head sparse kernel. Prefill arena layout
  aliases `mo` onto `cur`, GDN `vn` onto `qkv`, MoE late buffers onto disjoint-lifetime slots, and
  router-logit/latent buffers into the expert tile region (arena 372.2 -> 348.7 MiB at chunk 1024),
  cutting hosted experts 1.547 -> 1.500 GiB (48 MiB less PCIe traffic per token) with prefill chunk
  1024 unchanged. Server benchmark (UD hl9 ctx32768): short decode **145.3 tok/s** (1376.5 ms/200,
  was 144.2), warm 5406-token prefill **1952.7 ms / 2768.5 tok/s** (was 1969.8 / 2744.5), 5406-prompt
  decode 137.73 tok/s (was 137.07). Long-context step profile at pos 32000: timed total
  8103.8 -> **7618.2 us** (-6.0%): `nano_attn_topk` 517.6 -> 216.0 us, `nano_attn_score` 181.3 ->
  114.6 us, `nano_attn_sparse` 155.9 -> 138.0 us; short step timed total ~7.04-7.10 ms (score 48 -> 14
  us). An exp-hoisting combine rewrite was tried and reverted (no gain). Parity unchanged: UD e2e 16/16
  worst KL 5.1e-10, GSQ e2e 16/16 worst KL 2.5e-10, MTP worst KL 3.34e-10; prefill 3/3 (21-token
  KL 1.23e-4, two-chunk 2.70e-3, snapshot max diff 0); long e2e selection path KL 1.3e-4.
- N3 MTP draft: `matvec` MXFP4 (`mv_mxfp4.comp`, `inc/unit_mxfp4.glsl`, unit = 128 weights = 68 B) and
  `engine::nano::NanoMtpDecoder` (block 40 of the separate GGUF, reuses the attention/MoE/norm kernels).
  `tests/nano_mtp.rs`: catch-up pairing parity vs `reference::nano::forward_mtp` — worst KL 1.5e-10,
  hidden rel-L2 7.1e-6, 10/10 argmax equal (Q8_0 MTP GGUF; BF16 file uses the same BF16/Q8_0 matvecs).
  `tests/nano_mxfp4.rs`: `mv_mxfp4` vs `quant::deq_mxfp4`, rel 4.7e-7.
- N3 template: `crates/template` gains the NemoChonk kind (embedded llama.cpp `mistralai-NemoChonk.jinja`,
  selected for `general.architecture = nemochonk` when the GGUF has no chat template): Ministral-3 message
  rewriting (`reasoning_content` -> thinking block), efforts low/high/max (off/none = default high, xhigh
  rejected), tools/tool results/`[IMG]`/prefix/json_schema; `tests/nemochonk.rs` unit-tested (not yet
  compared against a live llama-server `/apply-template`).
- N3/N8 Nano server (new crate `crates/nano-server`, binary `amd-engine-nano-server`; Qwen4 server untouched):
  `--model`/`NANO_MODEL`, `--ctx`, `--host-expert-layers`, `--preload`, `--idle-unload`, sampling defaults;
  `/v1/chat/completions` (stream + non-stream, `reasoning_content`, tool calls), `/v1/models`, `/health`,
  `/tokenize`, `/detokenize`, `/apply-template`, `/slots`, `/metrics`; worker thread with lazy load/unload,
  `NanoDecoder::reset()/destroy()`, chunked prefill + decode steps with the GPU sampler (mt19937/penalties),
  Nano marker parser (`[THINK]`/`[/THINK]`/`[TOOL_CALLS]NAME[ARGS]{json}`). Smoke-tested on port 8091
  (`--ctx 32768 --host-expert-layers 16`): `/health`, `/v1/models`, `/apply-template`, `/tokenize`,
  non-stream + stream chat (reasoning + content deltas), tool call (`finish_reason: tool_calls`),
  266-token prompt = 2 prefill chunks (476 tok/s prompt, ~80-98 tok/s decode), error paths (xhigh 400,
  empty messages 400), clean unload on exit.
- N3/N8 prefix caching: `NanoDecoder::snapshot(len)` / `restore(&snap)` (`engine::nano::snapshot`) save
  the GDN state + conv rings and the `0..len` attention KV planes (k, v, indexer k) in host memory; the
  worker keeps an LRU set of recent finished sequences (token ids + snapshot, 8 entries / 1 GiB host
  budget) and restores the longest one that prefixes the new prompt, prefilling only the suffix.
  `tests/nano_prefill.rs` `prefill_snapshot_restore`: restored state gives bit-identical logits (max
  diff 0). Server smoke on the 5406-token prompt: turn 2 (5413 tokens, 5406 cached) TTFT 3350 ms cold
  → 89 ms warm even with an auxiliary title request in between (prompt_n 7, prompt_s 72 ms including
  the first decode step); warm and cold turn-2 responses identical.
- N3 decode kernel/graph pass (committed as `4b07c4d` on `c392f2c`): `nano_gdn_delta` keeps the GDN state in
  registers across the three householder steps and stores it once; `nano_gdn_norm` runs one warp per
  head (32 threads, 2 values/lane, no shared memory or barriers); the MoE graph is reordered so
  router + latent_down are issued during the mixer, routing during the mixer barriers, independent
  FFN groups share barriers, and the routed up kernel writes relu² directly into `h`; the K=768 routed
  IQ up kernels (`mvr_iq_*_768_fast`, Nano-only; MTP uses MXFP4) fuse the soft-capped relu² epilogue;
  new rows-walking Q8_0 latent kernels `nano_mv_q8_3072` / `nano_mv_q8_768` dispatch through
  `q8_latent`. Server decode 200 tokens **151.9–152.4 tok/s** in the pass sweep (145.3 at `c392f2c`);
  a re-run after a desktop/GPU clock-state change measured 142.2 tok/s greedy / 141.2 default sampling
  (same server flags), so absolute rates depend on desktop/clock state and only same-session A/B is
  comparable. Parity: UD e2e 16/16 argmax, worst KL 5.8e-10, logits rel-L2 1.1e-5; long e2e argmax
  equal, KL 4.0e-4; prefill suite 3/3 (21-token KL 1.23e-4, two-chunk 2.70e-3, snapshot diff 0);
  MTP worst KL 3.34e-10 / hidden rel-L2 9.4e-6. Tried/reverted
  without a measurable win: rows-walking Q5_K K=3072 kernel (`mvd_q5_k_3072`; head 0.66 -> 0.63 ms
  but end-to-end unchanged), hoisting the IQ1_S x-sum out of the row loop, single-warp top-10
  routing, `nano_gdn_conv_prep` rewrite, Q8_0 aligned-load decoder.
- N3 MTP draft shortlist + memory fit: `data/nano_draft_vocab.u32` (built by the `nano_draft_vocab`
  example) holds 40,960 static tokens: 1,000 special/control tokens, all 256 byte tokens, then corpus
  frequency over ~159M local tokens (held-out coverage 99.869% of 17.75M tokens). The draft head
  shortlist keeps `static + ring` slots (40,960 + 8,192); Q8_0 output rows are 3,264 B, so 49,152
  slots take 160.4 MB. `NanoMtpDecoder::set_shortlist` gathers the rows
  on the device; `set_shortlist_host` reads them from the MTP file/mmap (uploaded static/initial
  slots once, ring slots uploaded from a host staging buffer on the next draft step) and requires
  `load_mtp(..., skip_output = true)`. `load_mtp` never uploads `token_embd.weight` (host lookup) and
  can likewise keep the routed MXFP4 experts of block 40 in host memory. Full head vs shortlist over
  480 generated pairs (5 prompts x 96 tokens, `examples/nano_mtp_accept`): draft step 1.75–1.78 ->
  **0.75–0.81 ms**, identical
  draft tokens and shortlist misses on the GPU-gathered and host-row paths (13/480 misses for the
  frequency list); overall top-1 acceptance 78.5%; p>=0.70 92.8%, p>=0.90 97.0%, p>=0.95 97.8%
  (margin >=6: 100%, 3–6: 91%, 1–3: 71%, <1: 44%). Memory at `--ctx 32768 --host-expert-layers 9`
  (`reserve 0.25 GiB`): trunk 22.84 GiB device + 1.64 GiB host; MTP with skipped output and host
  experts 0.08 GiB device weights + 160 MB shortlist head + caches (0 BAR), leaving 0.357 GiB device
  free before the lazy prefill arena; hosted block-40 experts raise the draft step to **2.13 ms**
  (PCIe ~23–26 GB/s for 33 MB of selected MXFP4 experts) versus 0.76 ms with the full MTP on device.
- N3 MTP speculation feasibility (not wired into the server): trunk decode per token reads ~2.98 GB
  dense/head/router (3.5 ms, near bandwidth), ~455 MB of routed experts (device + 34 MB over PCIe
  from the 1.64 GiB hosted experts, ~2.7 ms) and ~0.9 ms custom kernels. Multi-column dense matvec
  timing over all non-expert trunk tensors: cols 1/2/3/4 = 3.46/4.15/5.27/6.05 ms, so a 2-column
  verify window saves ~2.8 ms over two plain steps, but routed experts and most custom kernels scale
  per column (expert overlap across tokens is small), giving a ~10.5–11.5 ms 2-token window vs
  13.8 ms sequential. With the hosted MTP draft at 2.13 ms (plus cheap catch-up cells), depth-1
  greedy gating at p>=0.90 (55% of steps, ~97% top-1 acceptance) nets roughly break-even at best;
  moving ~1.6 GiB of trunk experts back to host to fit MTP on device costs 0.63–0.92 ms/token per
  GiB (~1.4–1.6 ms/token), more than the ~0.7–0.9 ms/token saved by a 1.37 ms cheaper draft. Kept
  shortlist/loader work; `--mtp` remains accepted-but-ignored. Revisit if a cheaper draft (or
  token-overlap/N-gram drafting) and a columnized Nano verify window can be justified.
- N3 decode pass 2 (on `4b07c4d`): `nano_hc_update_read` fuses every residual update
  (`hc_write`/`hc_add_write`) with the following HC read (one or two norms; 8 spec-constant variants
  for F32-mix/add/two), replacing 72 update+read kernel pairs per step and their barriers (~0.045
  ms/token, ~0.7%); the old `nano_hc_write`/`nano_add_hc_write` decode pipelines and shaders are
  removed (prefill keeps its `*_b` kernels). `nano_gdn_out` (superseded: removed in the final pass below, where
  `nano_gdn_norm` + generic matvec measured faster) fused the 24x64 GDN output norm + Q6_K
  K=1536/rows=3072 matvec in the generic skeleton order for 31/32 GDN layers; the lone Q5_K layer
  kept `nano_gdn_norm` + generic matvec (~0.025-0.027 ms/token). `nano_gdn_conv_prep` is now
  warp-per-(head,group) with 4 channels/lane via vec4 loads/stores and subgroupAdd L2 norm (no
  barriers; ~0.021 ms/token vs the old fused kernel, skip upper bound 0.059 ms). Q8_0 beta/alpha
  multi-matvec moved before the first mixer barrier (~0.010-0.012 ms/token). Nano enables
  `mvd_q5_k_4096` by default (`AMD_ENGINE_MVD_Q5_K_4096=0` keeps the old kernel) for the shared-expert
  down Q5_K K=4096 rows=3072 projection (~0.022 ms/token; e2e step KL 1.72e-6 vs 1.73e-6).
  Same-process A/B warm decode (`--ctx 32768 --host-expert-layers 9 --reserve 0.25`, 50 warmup +
  150 steps) went from ~6.82-6.87 to **~6.76 ms/token (~147.8 tok/s)**, total ~0.10-0.12 ms/token
  (~1.5-1.8%). Back-to-back server A/B on the 23-token `sea` prompt / 200 greedy tokens
  (`--ctx 32768 --host-expert-layers 9`, six 200-token requests per binary): `4b07c4d` median
  1413.6 ms / 141.48 tok/s (7.068 ms/token) -> new 1391.2 ms / **143.77 tok/s** (6.956 ms/token),
  -0.112 ms/token (+1.61%); absolute rates still depend on clock/desktop state. Warmed microbench
  (`nano_parts_tmp`, deleted): non-expert dense matvecs 3.40-3.43 ms/token at 871-875 GB/s (near HBM
  peak), routers 0.218 ms (807 GB/s), routed experts with barriers 0.510 up-device / 0.496
  down-device / 0.678 up-host / 0.612 down-host ms, no-barrier device 0.449/0.388 ms, host PCIe
  ~26-27 GB/s (~1.29 ms/token total). Tried/reverted without a consistent e2e win: fusing relu²
  epilogue into Q5_K/Q4_K/IQ4_XS skeleton matvecs (`nano_mv_*_relu2` was 0.045-0.055 ms/token
  slower, likely epilogue register pressure), combined `uvec4` IQ LUT shared load (same 836-845 GB/s),
  router/shape sweeps (`MV_WALL`, `MV_RULES=32x128`, `MVR_IQ_RPG_768/4096`, Q4_K/Q5_K rules).
  Parity on cleaned tree (UD-IQ2_XXS): e2e 16/16 argmax worst KL 8.6e-10 / rel-L2 1.0e-5; long e2e
  (2100 prompt, 4 gen) argmax equal KL 4.0e-4; prefill 3/3 (21-token KL 1.19e-4, continuation step
  KLs 5.38e-5/1.72e-6/2.12e-6/3.16e-6, two-chunk KL 2.70e-3, snapshot max diff 0); MTP worst KL
  3.95e-11 / hidden rel-L2 2.20e-6; engine lib 55 passed/4 ignored, nano-server 10 passed.
- N3 prefill/host-cache pass: WMMA indexer-score and sparse-attention prefill kernels
  (`nano_attn_score_wmma`, `nano_attn_wmma`) replace the f16 score and h8 sparse paths; the
  single-workgroup `nano_moe_sort` is replaced by a parallel three-pass sort (`nano_moe_hist`,
  `nano_moe_prefix`, `nano_moe_scatter`); shared f16 IQ grid tables (`quant::iq_tables`,
  `iq_lut.glsl`) serve prefill GEMMs and the fast rows kernels (IQ1_S x-sum hoisted out of the row
  loop); `nano_gdn_delta_b` keeps only the 64 value rows and the GDN decode state shrinks to those
  64 rows (`nano_gdn_delta` grid [16,24]); the fused `nano_gdn_out` is removed. `select_host` now
  minimizes host bytes and then maximizes an upper-middle block prior (`peak = 3*n_layer/4`, +5 for
  attention layers): at `--ctx 32768 --host-expert-layers 9` UD-IQ2_XXS hosts 4 layers (blk 14
  down, blk 29/30/32 up; 1.59 GiB) and a 347 MiB 4-layer hot-expert cache shares the prefill arena.
  `HotCache` mirrors routed ids from `nano_moe_route` into a BAR buffer, promotes up to 2
  experts/layer per step (margin 1, 16-job / 16 MiB budget, rotating layer cursor), and
  `nano_hot_copy` copies them from host into the arena pool at the start of the next step; tables
  are invalidated on every prefill chunk. `MvArgs`/`Batch` carry an optional `addr_tab`, honored by
  the fast IQ rows kernels. Same-session ABBA server A/B (`--ctx 32768 --host-expert-layers 9
  --preload`, UD-IQ2_XXS, 23-token prompt / 200 decode tokens and 18,397-token prompt / 4 generated;
  10 decode and 6 prefill requests per binary): decode 146.78 -> 170.54 tok/s (+16.2%; TTFT 83 -> 72
  ms), prefill 2124.7 -> 2910.5 tok/s (+37.0%; TTFT 8.66 -> 6.32 s), outputs identical. Same-session
  llama.cpp master (76559a2ae, HIP, `-ngl 99 -fa on -ncmoe 8`): pp8192 717.2-739.5 tok/s,
  tg256 62.7-66.4 tok/s across runs.
  Parity on the final tree (UD-IQ2_XXS): prefill 3/3 (21-token KL 1.40e-3, four continuation steps
  KL 6.94e-4/1.90e-5/9.59e-5/1.11e-4, two-chunk KL 9.83e-4, snapshot max diff 0); e2e 16/16 argmax,
  worst KL 8.6e-10, rel-L2 1.0e-5; long e2e (2100 prompt, 4 generated) argmax equal, KL 4.0e-4,
  rel-L2 8.2e-3; MTP worst KL 3.95e-11 / hidden rel-L2 2.20e-6; MXFP4 rel 4.7e-7; `nano::load` unit
  test passes. All GPU tests were run with `--test-threads=1`.
- TODO: host-expert placement + ngram prefetch oracle, spec decode loop wiring (MTP drafts + trunk verify;
  `--mtp` accepted but ignored), compare rendered prompts against live llama-server `/apply-template`.
