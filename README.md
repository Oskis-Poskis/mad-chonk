<div align="center">

# mad-chonk

**A hyper-optimized Vulkan inference engine for Qwen4 MoE and Mistral 5 on the Radeon RX 7900 XTX.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.99.1-orange?logo=rust&logoColor=white)](rust-toolchain.toml)
[![Vulkan](https://img.shields.io/badge/Vulkan-RADV-red?logo=vulkan&logoColor=white)](https://www.vulkan.org/)
[![GPU](https://img.shields.io/badge/GPU-RX%207900%20XTX-ED1C24?logo=amd&logoColor=white)](#requirements)

[speed](#speed) · [mad-chonk-nano](#mad-chonk-nano) · [mad-chonk-qwen4](#mad-chonk-qwen4) · [run](#run) · [credits](#credits)

</div>

<a id="speed"></a>

## Speed on RX 7900 XTX

*Explain code workload · 5-seed median · cold prompt · 512 output tokens · same model and KV precision for both engines*

| Engine | Context | Metric | llama.cpp | mad-chonk | Speedup |
| --- | ---: | --- | ---: | ---: | ---: |
| **mad-chonk-nano** | 131072 | Prefill | 1,170 | **3,561** | 3.04× |
| | | Decode | 55.7 | **185.2** | 3.32× |
| **mad-chonk-qwen4** | 262144 | Prefill | 2,862 | **5,447** | 1.90× |
| | | Decode | 153.2 | **381.1** | 2.49× |

- **llama.cpp:** stock master `a1798ca`, HIP, same GGUF and KV precision as mad-chonk.
- **Nano flags:** `-ngl 999 -fa on -ctk q8_0 -ctv q8_0 -ncmoe 10` (no MTP).
- **Qwen4 flags:** `-ngl 999 -fa on -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 3 -ctkd f16 -ctvd f16` — MTP3 with F16 draft KV, no adaptive depth cap; mad-chonk uses adaptive gated MTP3 (on by default).

### Workload benchmarks

*Median of 5 seeds · 512 output tokens · cold prompt · Prefill/Decode in tok/s · TTFT = time to first token*

**mad-chonk-nano** · no MTP · measured with temp 1.0 / top_p 0.95 / top_k 20 (shared benchmark protocol) · launch defaults: temp 1.0 / top_p 1.0 / top_k 0 (off) / min_p 0.005

| Workload | Context | Input | Prefill | TTFT | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 128K | 385 | 1,497 | 0.26 s | 189.4 |
| Copy | 128K | 1,221 | 2,790 | 0.44 s | 190.0 |
| Script | 128K | 77 | 696 | 0.12 s | 182.0 |
| Explain code | 128K | 18,397 | 3,561 | 5.17 s | 185.2 |
| Source code | 128K | 119,810 | 3,354 | 35.73 s | 178.6 |
| Reasoning | 256K | 385 | 1,430 | 0.27 s | 181.7 |
| Copy | 256K | 1,221 | 2,681 | 0.46 s | 187.1 |
| Script | 256K | 77 | 630 | 0.13 s | 180.2 |
| Explain code | 256K | 18,397 | 3,500 | 5.26 s | 183.0 |
| Source code | 256K | 235,355 | 3,118 | 75.47 s | 163.5 |

**mad-chonk-qwen4** · adaptive MTP3 · temp 1.0 / top_p 0.95 / top_k 20 (launch defaults)

| Workload | Context | Input | Prefill | TTFT | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 128K | 407 | 3,884 | 0.11 s | 357.1 |
| Copy | 128K | 1,307 | 5,205 | 0.26 s | 373.4 |
| Script | 128K | 100 | 1,938 | 0.06 s | 368.4 |
| Explain code | 128K | 19,505 | 5,365 | 3.64 s | 376.1 |
| Source code | 128K | 127,998 | 5,096 | 25.13 s | 320.0 |
| Reasoning | 256K | 407 | 3,918 | 0.11 s | 363.8 |
| Copy | 256K | 1,307 | 5,253 | 0.26 s | 381.3 |
| Script | 256K | 100 | 1,968 | 0.06 s | 368.0 |
| Explain code | 256K | 19,505 | 5,447 | 3.59 s | 381.1 |
| Source code | 256K | 249,978 | 4,989 | 50.11 s | 327.3 |

- **Reasoning** — logic puzzle with step-by-step verification.
- **Copy** — Python module returned with added type hints.
- **Script** — Bash project-setup script with short, command-heavy output.
- **Explain code** — developer guide for a C++ source file.
- **Source code** — same guide for a larger set of engine source files.
- Nano renders the prompts with a different chat template, so input token counts differ.

**Nano MTP:** not enabled. At 128K a draft step costs about 0.9 ms; with current verify costs, 2–3 drafts are at best ~0–10% faster and become slower when host-expert cache misses grow. Making it pay needs multi-column dense and routed-expert kernels, an MTP attention kernel, a verify/rollback path, and higher draft acceptance or a cheaper draft.

## Engines

Both targets are single-model engines: a Rust host, hand-written GLSL Vulkan compute kernels, and an OpenAI-compatible HTTP server.

| | **mad-chonk-nano** | **mad-chonk-qwen4** |
| --- | --- | --- |
| Model | NemoChonk 95B-A7B · `UD-IQ2_XXS` | Qwen4-35B-A3B Swift Heretic · `IQ3_XXS` |
| Defaults | `--ctx 131072 --kv q8 --host-expert-layers 10` | `--ctx 262144 --kv f16 --spec 3` |
| Sampling | temp 1.0 · top_p 1.0 · top_k 0 · min_p 0.005 | temp 1.0 · top_p 0.95 · top_k 20 |
| Experts | up to 10 trunk layers in system RAM: 2.8 GiB @128K, 3.6 GiB @256K | all 40 trunk layers on GPU |
| VRAM used | 23.7 GiB @128K, 23.7 GiB @256K | 18.6 GiB @128K, 21.5 GiB @256K |
| Host RAM | 2.8/3.6 GiB experts `mmap`'d; ~0.2 GiB anonymous + ≤4 GiB prefix snapshots | weights `mmap`'d (page cache); ~0.1 GiB anonymous |
| MTP | not enabled (`--mtp` accepted, not wired) | adaptive gated 3-draft MTP |

VRAM used is the card's `mem_info_vram_used` after load (desktop included, ~0.15 GiB). The engine's `loaded … GiB device` log line counts weight arenas only; KV cache, scratch, and the prefill/hot-cache pool are on top of that. Host experts and weights are read from the GGUF with `mmap`, so system RAM is page cache rather than anonymous heap; the process stays around 0.1–0.2 GiB anonymous (plus Nano's bounded prefix snapshots). `--ctx 262144` is supported by both engines; `mad-chonk-nano` at 256K keeps 3.6 GiB of experts in host RAM instead of 2.8 GiB to make room for the Q8 KV cache. On an RX 7900 XTX the tuned decode/prefill preset is enabled automatically (`AMD_ENGINE_XTX_PRESET=0` disables it for Qwen4). See [`docs/server.md`](docs/server.md) for the full CLI and API.

## Run

Build once:

```sh
cargo build --release
```

```sh
# mad-chonk-nano — NemoChonk, default ctx 131072
target/release/mad-chonk-nano \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf

# mad-chonk-qwen4 — Qwen4-35B-A3B, default ctx 262144
target/release/mad-chonk-qwen4 \
  --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

Both listen on `http://127.0.0.1:8090`. Use `--port 8091` to run them side by side. There is no authentication; keep them on loopback or behind a trusted proxy.

Check a Qwen4 model without starting the server:

```sh
target/release/mad-chonk --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf info
```

Minimal request (use `"model": "amd-engine"` with `mad-chonk-qwen4`):

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nano","messages":[{"role":"user","content":"Hello"}]}'
```

## mad-chonk-nano

NemoChonk via `mad-chonk-nano`.

- Tested model: [Unsloth NemoChonk GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF), `UD-IQ2_XXS`.
- Defaults: `--ctx 131072`, `--kv q8`, `--host-expert-layers 10`, model alias `nano`, Mistral 5 Nano model-card sampling.
- Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/apply-template`, `/slots`, `/metrics`, `/health`.

## mad-chonk-qwen4

Qwen4-35B-A3B via `mad-chonk-qwen4`; inspect models with the `mad-chonk` CLI.

- Supported: Qwen4-35B-A3B GGUF, including the `UD-IQ4_XS` layout and SC117 quant layouts (such as the Swift Heretic GSQ-RCO `IQ3_XXS` build). The second shard is read beside the first.
- Defaults: `--ctx 262144`, `--kv f16`, adaptive gated 3-draft MTP, model alias `amd-engine`; `65536`, `131072`, and other multiples of 4096 are also supported.
- Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/apply-template`, `/metrics`, `/slots`, and `/v1/messages` (Anthropic API).
- The model reasons before answering; `reasoning_content` counts toward `max_tokens`. `"chat_template_kwargs": {"enable_thinking": false}` skips reasoning. See [`docs/server.md`](docs/server.md) for the full API.

## Requirements

- Linux with Mesa RADV
- Radeon RX 7900 XTX (gfx1100) with `VK_KHR_cooperative_matrix`
- Rust 1.99.1 (pinned in `rust-toolchain.toml`)
- `glslangValidator` 16.6 or newer

Model weights are not included in this repository and keep their own licenses.

## Testing

`./check.sh` runs file-length checks, formatting, Clippy, and the workspace tests. Tests that need the GPU or model files are skipped or `#[ignore]`d; run GPU tests one at a time with `--test-threads=1`.

## Repository layout

- `crates/nano-server` — NemoChonk server (`mad-chonk-nano`).
- `crates/server`, `crates/cli` — Qwen4 server (`mad-chonk-qwen4`) and model CLI (`mad-chonk`).
- `crates/engine`, `crates/gpu`, `kernels/` — shared engine, Vulkan host layer, and GLSL kernels.
- `crates/model`, `crates/gguf`, `crates/quant`, `crates/tokenizer`, `crates/template`,
  `crates/reference`, `crates/vision` — model loading, quant formats, reference code, and
  supporting components.
- `docs/server.md` — server API guide. `bench/` — benchmark protocol and prompts.

## Credits

- **Crimson** (Maggus407) — the base codebase and engine.
- **zubenelakrab/AMD-RX7900XT-Qwen4-Engine** (Pablo Aguilar) — decode and prefill
  optimizations, DFlash2 drafter, wide-K kernels, WMMA prefill/restore, and
  `scripts/long_ctx_gate.py`.
- **MAD-Engine** (sxiii) — needle `tail`/`--triple`, multilingual workload, and `chunked_prep`.
- **jarojarojaro-jaro** — SC117 quant support, IQ kernels, draft shortlist, prefix cache, and
  related kernel work in this branch.
- **FoxesRCool1** — 8,192-token routed-expert prefill batches (PR #17).
- **Caleb Ellis** — clippy fix and file splits.
- **llama.cpp / ggml** — NemoChonk reference, quant formats, tokenizer, chat template, and
  benchmark source text.
- **Strata** (Niko1221; AlligatorDan/Strata-7900XTX) — looped adapter math and kernels.
- **scoria** and **hipfire** — design references.
- **Claude** (Anthropic), **DeepSeek**, and **Qwen** — AI co-authors of the engine work.

The code is MIT licensed; see [`LICENSE`](LICENSE) and
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) for third-party notices and license texts.
Model weights are not part of this repository and keep their own license.
