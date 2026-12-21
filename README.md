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

**Speed on RX 7900 XTX · tokens per second**

| Engine | Context | Metric | llama.cpp | mad-chonk |
| --- | ---: | --- | ---: | ---: |
| **mad-chonk-nano** | 131072 | Prefill | 717–756 | **3,560.7** |
| | | Decode | 62.7–66.4 | **185.2** |
| **mad-chonk-qwen4** | 262144 | Prefill | 3,600–3,900 | **5,300–5,400** |
| | | Decode | 160–200 | **330–380** |

Nano is NemoChonk 95B-A7B (`UD-IQ2_XXS`); Qwen4 is Qwen4-35B-A3B (`IQ3_XXS`). The llama.cpp
references were measured on the same RX 7900 XTX: mad-chonk-nano against llama.cpp master
`76559a2ae` (HIP, `-ngl 99 -fa on -ncmoe 8`) for pp8192/tg256, and mad-chonk-qwen4 against
llama.cpp's rdna-boosts fork (ROCm, 131072 context, Q8_0 KV, MTP n3) on the base GSQ-RCO
`IQ3_XXS` build. Prompt lengths differ between engines, so compare each pair within its own
engine's rows.

Both engines run at their default settings in the table: mad-chonk-nano uses Q8 K/V with 10
host-expert layers, and mad-chonk-qwen4 uses the Swift Heretic `IQ3_XXS` build with F16 K/V and
speculative decoding. mad-chonk-nano supports 262144 context as well; see the workload
benchmarks below. Absolute rates vary a few percent with desktop load and clocks.

**Workload benchmarks**

*Median of 5 seeds · 512 output tokens · temp 1.0 / top_p 0.95 / top_k 20 · cold prompt · Prefill/Decode in tok/s · TTFT = time to first token*

**mad-chonk-nano**

| Workload | Context | Input | Prefill | TTFT | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 128K | 385 | 1,497 | 257 ms | 189.4 |
| Copy | 128K | 1,221 | 2,790 | 438 ms | 190.0 |
| Explain code | 128K | 18,397 | 3,561 | 5.17 s | 185.2 |
| Source code | 128K | 119,810 | 3,354 | 35.73 s | 178.6 |
| Reasoning | 256K | 385 | 1,430 | 269 ms | 181.7 |
| Copy | 256K | 1,221 | 2,681 | 456 ms | 187.1 |
| Explain code | 256K | 18,397 | 3,500 | 5.26 s | 183.0 |
| Source code | 256K | 235,355 | 3,118 | 75.47 s | 163.5 |

**mad-chonk-qwen4**

| Workload | Context | Input | Prefill | TTFT | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 128K | 407 | 3,884 | 113 ms | 357.1 |
| Copy | 128K | 1,307 | 5,205 | 259 ms | 373.4 |
| Explain code | 128K | 19,505 | 5,365 | 3.64 s | 376.1 |
| Reasoning | 256K | 407 | 3,918 | 111 ms | 363.8 |
| Copy | 256K | 1,307 | 5,253 | 257 ms | 381.3 |
| Explain code | 256K | 19,505 | 5,447 | 3.59 s | 381.1 |
| Source code | 256K | 249,978 | 4,989 | 50.11 s | 327.3 |

Nano renders the same prompts with a different chat template, so its input token counts differ from Qwen4.
Workloads: Reasoning is a logic puzzle; Copy returns a Python module with type hints; Explain code writes
a markdown developer guide to a C++ source file from llama.cpp's HTTP server; Source code does the same
for llama.cpp's memory/KV/batch/context source files. [Visual speed card](docs/speed-card.svg).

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
- Defaults: `--ctx 131072`, `--kv q8`, `--host-expert-layers 10`, model alias `nano`, and
  Mistral 5 Nano model-card sampling (`temperature` 1.0, `top_p` 1.0, `top_k` off, `min_p` 0.005).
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
