# mad-chonk

A Vulkan compute engine for **NemoChonk (Mistral 5 Nano 95B-A7B)** on the Radeon RX 7900 XTX.
It is an independent NemoChonk engine built from [Crimson](https://github.com/Maggus407/Crimson)'s
codebase: Rust host, hand-written GLSL compute kernels, an OpenAI-compatible server.

The model is a 40-block sparse-attention + gated-delta-net + MoE architecture (95B total, about
7B active). This fork targets the NemoChonk-Nano-95B-A7B-Preview GGUF layout and the
`tekken-num3` tokenizer.

## Speed

NemoChonk-Nano-95B-A7B-Preview, UD-IQ2_XXS, RX 7900 XTX 24 GB, `--ctx 32768
--host-expert-layers 9 --preload`, greedy. Same-session ABBA A/B between the prior branch state
(`81de017`) and the final tree:

| | Previous | Final | Change |
| --- | ---: | ---: | ---: |
| Decode, 23-token prompt, 200 tokens | 146.8 tok/s | 170.5 tok/s | +16.2% |
| Prefill, 18,397-token prompt | 2,124.7 tok/s | 2,910.5 tok/s | +37.0% |
| TTFT, short prompt | 83.1 ms | 71.8 ms | |
| TTFT, long prompt | 8.66 s | 6.32 s | |

Medians of 10 decode and 6 prefill requests per binary (two server runs each). The response
text was identical before and after. Absolute rates move by a few percent with desktop load
and GPU clocks, so use same-session A/B numbers for comparisons.

For context, llama.cpp master `76559a2ae` (HIP, `-ngl 99 -fa on -ncmoe 8`) measured
717–756 tok/s for pp8192 and 62.7–66.4 tok/s for tg256 across runs on this machine.

What moved the numbers:

- **Prefill**: WMMA indexer-score and sparse-attention kernels, a parallel three-pass MoE sort,
  shared f16 IQ grid tables, and a host-expert placement that prefers the upper-middle block
  range.
- **Decode**: an online hot-expert cache in the shared prefill arena (4 layers, about 347 MiB;
  2 experts per layer per step), 64-row GDN state compaction, and faster IQ rows kernels.
- **Removed**: the fused `nano_gdn_out` path, which was slower than `nano_gdn_norm` plus the
  generic matvec.

Parity on the final tree (UD-IQ2_XXS): prefill 3/3, e2e 16/16 argmax (worst KL 8.6e-10, logits
rel-L2 1.0e-5), long e2e argmax equal (KL 4.0e-4), MTP worst KL 3.95e-11 / hidden rel-L2
2.20e-6, MXFP4 rel 4.7e-7. Run GPU tests one at a time with `--test-threads=1`.

## Build and run

Requirements: Linux, a Radeon RX 7900 XTX (gfx1100) with Mesa RADV and
`VK_KHR_cooperative_matrix`, Rust 1.99.1 (pinned in `rust-toolchain.toml`), and
`glslangValidator` 16.6 or newer.

```sh
cargo build --release -p nano-server

target/release/amd-engine-nano-server \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf \
  --ctx 32768 --host-expert-layers 9 --preload
```

The server listens on `127.0.0.1:8090`. It has no authentication; keep it on loopback.

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nano",
    "messages": [{"role": "user", "content": "Write a short paragraph about the sea."}],
    "max_tokens": 200,
    "temperature": 0
  }'
```

The default model alias is `nano`. Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`,
`/detokenize`, `/apply-template`, `/slots`, `/metrics`, `/health`. `--ctx` defaults to 65536 and
`--host-expert-layers` to 10 (0 keeps all experts on the GPU). `--mtp` is accepted, but MTP
drafting is not wired into the server yet.

The tested file is from the [Unsloth NemoChonk GGUF
repo](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF). The engine accepts
this 40-block NemoChonk shape only. The weights are under the [Mistral 5 ecosystem open weight
license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md),
not the MIT license of this repository.

The repository keeps Crimson's full history and the rest of the tree. The NemoChonk path is
`crates/nano-server`, `crates/engine/src/nano*`, `crates/model/src/nano.rs`, and
`crates/reference/src/nano.rs`; the port notes and measurements are in `research/06-nano-port.md`.

## Credits

- **Crimson** (Maggus407) — the base codebase and engine.
- **zubenelakrab/AMD-RX7900XT-Qwen4-Engine** (Pablo Aguilar) — decode and prefill optimizations,
  DFlash2 drafter, wide-K kernels, WMMA prefill/restore, and `scripts/long_ctx_gate.py`.
- **MAD-Engine** (sxiii) — needle `tail`/`--triple`, multilingual workload, and `chunked_prep`.
- **jarojarojaro-jaro** — SC117 quant support, IQ kernels, draft shortlist, prefix cache, and
  related kernel work in this branch.
- **FoxesRCool1** — 8,192-token routed-expert prefill batches (PR #17).
- **Caleb Ellis** — clippy fix and file splits.
- **llama.cpp / ggml** — NemoChonk reference, quant formats, tokenizer, chat template, and
  benchmark source text.
- **Strata** (Niko1221; AlligatorDan/Strata-7900XTX) — looped adapter math and kernels.
- **scoria** and **hipfire** — design references.
- **DeepSeek** and **Qwen** — co-authors of the NemoChonk work.

The code is MIT licensed; see `LICENSE` and `THIRD-PARTY-NOTICES.md` for third-party notices and
license texts. Model weights are not part of this repository and keep their own license.
