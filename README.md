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

**Speed on RX 7900 XTX · greedy generation · tokens per second**

| Engine | Model | Quant | Context | Metric | llama.cpp (tok/s) | mad-chonk (tok/s) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| **mad-chonk-nano** | NemoChonk (Mistral 5 Nano 95B-A7B) | `UD-IQ2_XXS` | 32768 | Prefill | 717–756 | **2,910.5** |
| | | | | Decode | 62.7–66.4 | **170.5** |
| **mad-chonk-qwen4** | Qwen4-35B-A3B (Swift Heretic) | `IQ3_XXS` | 262144 | Prefill | 3,600–3,900 | **5,200–5,300** |
| | | | | Decode | 160–200 | **330–370** |

The llama.cpp references were measured on the same RX 7900 XTX: mad-chonk-nano against
llama.cpp master `76559a2ae` (HIP, `-ngl 99 -fa on -ncmoe 8`) for pp8192/tg256, and
mad-chonk-qwen4 against llama.cpp's rdna-boosts fork (ROCm, 131072 context, Q8_0 KV, MTP n3)
on the base GSQ-RCO `IQ3_XXS` build. Prompt lengths differ between engines, so compare each
pair within its own engine's rows.

The mad-chonk-nano rows use `--ctx 32768 --host-expert-layers 9`; the mad-chonk-qwen4 rows
use the Swift Heretic `IQ3_XXS` build at 131072/262144 context with F16 K/V and speculative
decoding. Absolute rates vary a few percent with desktop load and clocks.

**Workload benchmarks** (median of 5 seeds · temp 1.0 / top_p 0.95 / top_k 20 · 512 output tokens · cold prompt · first output is time to first token)

| Engine | Workload | Window | Input tokens | Output tokens | Prefill | First output | Decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NANO | Reasoning | 32K | 385 | 512 | 1,776 tok/s | 217 ms | 176.7 tok/s |
| NANO | Copy | 32K | 1,221 | 512 | 2,592 tok/s | 471 ms | 177.9 tok/s |
| NANO | Code guide | 32K | 18,397 | 512 | 2,913 tok/s | 6.32 s | 170.0 tok/s |
| QWEN4 | Reasoning | 128K | 407 | 512 | 3,929 tok/s | 111 ms | 339.3 tok/s |
| QWEN4 | Copy | 128K | 1,307 | 512 | 5,230 tok/s | 259 ms | 313.5 tok/s |
| QWEN4 | Code guide | 128K | 19,505 | 512 | 5,384 tok/s | 3.63 s | 352.2 tok/s |
| QWEN4 | Reasoning | 256K | 407 | 512 | 3,911 tok/s | 112 ms | 339.6 tok/s |
| QWEN4 | Copy | 256K | 1,307 | 512 | 5,197 tok/s | 260 ms | 312.9 tok/s |
| QWEN4 | Code guide | 256K | 19,505 | 512 | 5,340 tok/s | 3.66 s | 347.7 tok/s |
| QWEN4 | Source code | 256K | 249,978 | 512 | 4,896 tok/s | 51.07 s | 322.2 tok/s |

Nano uses a different chat template, so its rendered input token counts differ from Qwen4 for
the same prompt names. [Visual speed card](docs/speed-card.svg).

## Engines

| Engine | Model | Run with |
| --- | --- | --- |
| **mad-chonk-nano** | NemoChonk (Mistral 5 Nano 95B-A7B) | `mad-chonk-nano` |
| **mad-chonk-qwen4** | Qwen4-35B-A3B | `mad-chonk-qwen4`, `mad-chonk` CLI |

Both are single-model engines built on a Rust host, hand-written GLSL compute kernels, and an
OpenAI-compatible HTTP server.

## Run

Build once:

```sh
cargo build --release
```

```sh
# mad-chonk-nano — NemoChonk
target/release/mad-chonk-nano \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf

# mad-chonk-qwen4 — Qwen4-35B-A3B
target/release/mad-chonk-qwen4 \
  --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

Both listen on `http://127.0.0.1:8090`. Use `--port 8091` to run them side by side. There
is no authentication; keep them on loopback or behind a trusted proxy.

Check a Qwen4 model without starting the server:

```sh
target/release/mad-chonk \
  --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf info
```

Minimal request (use `"model": "amd-engine"` with mad-chonk-qwen4):

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nano","messages":[{"role":"user","content":"Hello"}]}'
```

## mad-chonk-nano

NemoChonk via `mad-chonk-nano`.

- Tested model: [Unsloth NemoChonk GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF),
  `UD-IQ2_XXS`.
- Defaults: `--ctx 131072`, `--kv q8`, `--host-expert-layers 10`, model alias `nano`.
- `--mtp` is accepted, but MTP drafting is not wired into the server yet.
- Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/detokenize`,
  `/apply-template`, `/slots`, `/metrics`, `/health`.

## mad-chonk-qwen4

Qwen4-35B-A3B via `mad-chonk-qwen4`; inspect models with the `mad-chonk` CLI.

- Supported: Qwen4-35B-A3B GGUF, including the `UD-IQ4_XS` layout and SC117 quant layouts
  (such as the Swift Heretic GSQ-RCO `IQ3_XXS` build). The second shard is read beside the first.
- Defaults: `--ctx 262144`, `--kv f16`, adaptive gated 3-draft MTP, model alias `amd-engine`;
  `65536`, `131072`, and other multiples of 4096 are also supported. On an RX 7900 XTX the tuned
  decode and prefill kernel preset is enabled automatically (`AMD_ENGINE_XTX_PRESET=0` turns it
  off).
- Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/apply-template`, `/metrics`,
  `/slots`, and `/v1/messages` (Anthropic API).
- The model reasons before answering; `reasoning_content` counts toward `max_tokens`.
  `"chat_template_kwargs": {"enable_thinking": false}` skips reasoning. See
  [`docs/server.md`](docs/server.md) for the full API.

## Requirements

- Linux with Mesa RADV
- Radeon RX 7900 XTX (gfx1100) with `VK_KHR_cooperative_matrix`
- Rust 1.99.1 (pinned in `rust-toolchain.toml`)
- `glslangValidator` 16.6 or newer

Model weights are not included in this repository and keep their own licenses.

## Testing

`./check.sh` runs file-length checks, formatting, Clippy, and the workspace tests. Tests that
need the GPU or model files are skipped or `#[ignore]`d; run GPU tests one at a time with
`--test-threads=1`.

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
