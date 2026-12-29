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

*Explain code workload · 5-seed median · cold prompt · 512 output tokens · same model, context, KV precision and sampling for both engines*

| Engine | Context | Metric | llama.cpp | mad-chonk | Speedup |
| --- | ---: | --- | ---: | ---: | ---: |
| **mad-chonk-nano** | 131072 | Prefill | 1,189 | **3,461** | 2.91× |
| | | Decode | 54.6 | **179.2** | 3.28× |
| **mad-chonk-qwen4** | 262144 | Prefill | 2,838 | **6,512** | 2.29× |
| | | Decode | 145.3 | **363.9** | 2.50× |

- **llama.cpp:** stock master `a1798ca`, HIP, same GGUF, context, KV precision and per-request sampling as each mad-chonk pair.
- **Nano flags:** `-c 131072 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -ncmoe 10` (no MTP).
- **Qwen4 flags:** `-c 262144 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 3 -ctkd q8_0 -ctvd q8_0` — MTP3 with Q8_0 draft KV, no adaptive depth cap; mad-chonk uses adaptive gated MTP3 (on by default).

Measurement: 5-seed medians, 512 output tokens, cold prompt, on an overclocked RX 7900 XTX; absolute rates vary a few percent with desktop load and clocks.

### Workload benchmarks

*Median of 5 seeds · 512 output tokens · cold prompt · Prefill/Decode in tok/s · TTFT = time to first token*

*Short prompts are latency-bound: Script's small prefill includes fixed per-request/chunk overhead, so its effective tok/s is much lower than the larger workloads.*

**mad-chonk-nano** · no MTP · launch defaults: temp 1.0 / top_p 1.0 / top_k 0 (off) / min_p 0.005

| Workload | 128K Input | 128K Prefill | 128K TTFT | 128K Decode | 256K Input | 256K Prefill | 256K TTFT | 256K Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 385 | 1,594 | 0.23 s | 182.0 | 385 | 1,488 | 0.25 s | 179.8 |
| Copy | 1,221 | 2,849 | 0.42 s | 186.2 | 1,221 | 2,691 | 0.45 s | 179.5 |
| Script | 91 | 690 | 0.11 s | 187.2 | 91 | 638 | 0.12 s | 180.8 |
| Explain code | 18,397 | 3,461 | 5.31 s | 179.2 | 18,397 | 3,398 | 5.41 s | 173.4 |
| Source code | 119,810 | 3,272 | 36.61 s | 168.8 | 235,355 | 2,998 | 78.51 s | 159.7 |

**mad-chonk-qwen4** · adaptive MTP3 · temp 1.0 / top_p 0.95 / top_k 20 (launch defaults)

| Workload | 128K Input | 128K Prefill | 128K TTFT | 128K Decode | 256K Input | 256K Prefill | 256K TTFT | 256K Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 407 | 4,250 | 0.10 s | 330.9 | 407 | 4,086 | 0.11 s | 328.0 |
| Copy | 1,307 | 5,798 | 0.23 s | 350.7 | 1,307 | 5,799 | 0.23 s | 350.6 |
| Script | 100 | 2,059 | 0.06 s | 392.2 | 100 | 2,036 | 0.06 s | 389.7 |
| Explain code | 19,505 | 6,581 | 2.97 s | 372.9 | 19,505 | 6,512 | 3.00 s | 363.9 |
| Source code | 127,998 | 6,218 | 20.59 s | 308.1 | 249,978 | 5,900 | 42.38 s | 338.2 |

- **Reasoning** — logic puzzle with step-by-step verification.
- **Copy** — Python module returned with added type hints.
- **Script** — Bash project-setup script with short, command-heavy output.
- **Explain code** — developer guide for a C++ source file.
- **Source code** — same guide for a larger set of llama.cpp source files.
- Nano renders the prompts with a different tokenizer and chat template, so input token counts differ.
- Input is total prompt tokens (`usage.prompt_tokens`); Nano's prefix cache reuses 14 template tokens, so its `timings.prompt_n` is 14 lower.

**Nano MTP:** not enabled. At 128K a draft step costs about 0.9 ms; with current verify costs, 2–3 drafts are at best ~0–10% faster and become slower when host-expert cache misses grow. Making it pay needs multi-column dense and routed-expert kernels, an MTP attention kernel, a verify/rollback path, and higher draft acceptance or a cheaper draft.

## Engines

Both targets are single-model engines: a Rust host, hand-written GLSL Vulkan compute kernels, and an OpenAI-compatible HTTP server.

| | **mad-chonk-nano** | **mad-chonk-qwen4** |
| --- | --- | --- |
| Model | Mistral 5 Nano (NemoChonk 95B-A7B) · `UD-IQ2_XXS` | Qwen4-35B-A3B Swift Heretic · `IQ3_XXS` |
| Defaults | `--ctx 524288 --kv q8 --host-expert-layers 13` | `--ctx 262144 --kv q8 --spec 3` |
| Sampling | temp 1.0 · top_p 1.0 · top_k 0 · min_p 0.005 | thinking: temp 1.0 · top_p 0.95 · top_k 20; no-thinking: temp 0.7 · top_p 0.8 · top_k 20 · presence 1.5 · min_p 0 |
| Experts | host expert tensors selected to fit VRAM (default cap 13 trunk layers) | all 40 trunk layers on GPU |
| VRAM used | 23.6 GiB @512K with vision (IQ3_XXS validation) | 17.2 GiB @128K, 18.8 GiB @256K |
| Host RAM | hosted experts `mmap`'d (14.5 GiB @512K with vision, 12.9 GiB @256K; IQ3_XXS validation); ~0.2 GiB anonymous + ≤4 GiB prefix snapshots | weights `mmap`'d (page cache); ~0.1 GiB anonymous |
| MTP | not enabled (`--mtp` accepted, not wired) | adaptive gated 3-draft MTP |

VRAM used is the card's `mem_info_vram_used` after load (desktop included, ~0.15 GiB). The engine's `loaded … GiB device` log line counts weight arenas only; KV cache, scratch, and the prefill/hot-cache pool are on top of that. Host experts and weights are read from the GGUF with `mmap`, so system RAM is page cache rather than anonymous heap; the process stays around 0.1–0.2 GiB anonymous (plus Nano's bounded prefix snapshots). `--ctx` accepts multiples of 4096: 16384–524288 for `mad-chonk-qwen4` and 4096–1048576 for `mad-chonk-nano`; `mad-chonk-nano` defaults to 512K with Q8 KV and `--host-expert-layers 13`, and the loader keeps only the host expert tensors needed to fit the card. With `--mmproj`, the Pixtral tower streams its weight tiles from host memory and reuses the decoder prefill arena as device scratch; on the IQ3_XXS validation model at 512K with vision it loads 18.7 GiB of device weights and 14.5 GiB of host experts, with ~23.6 GiB VRAM in use after load. `mad-chonk-qwen4` enables the tuned RX 7900 XTX decode/prefill preset automatically (`AMD_ENGINE_XTX_PRESET=0` disables it). See [`docs/server.md`](docs/server.md) for the full CLI and API.

## Run

Build once:

```sh
cargo build --release
```

```sh
# mad-chonk-nano — Mistral 5 Nano (NemoChonk 95B-A7B), default ctx 524288
target/release/mad-chonk-nano \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf

# mad-chonk-qwen4 — Qwen4-35B-A3B (Swift Heretic IQ3_XXS), default ctx 262144
target/release/mad-chonk-qwen4 \
  --model /path/to/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

Both listen on `http://127.0.0.1:8090`. Use `--port 8091` to run them side by side. There is no authentication; keep them on loopback or behind a trusted proxy.

Check a Qwen4 model without starting the server:

```sh
target/release/mad-chonk --model /path/to/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf info
```

Minimal request (use `"model": "amd-engine"` with `mad-chonk-qwen4`):

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nano","messages":[{"role":"user","content":"Hello"}]}'
```

## mad-chonk-nano

Mistral 5 Nano (NemoChonk 95B-A7B) via `mad-chonk-nano`.

- Tested model: [Unsloth NemoChonk GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF), `UD-IQ2_XXS` (the benchmarked model).
- Defaults: `--ctx 524288`, `--kv q8`, `--host-expert-layers 13`, model alias `nano`, Mistral 5 Nano model-card sampling.
- Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/apply-template`, `/slots`, `/metrics`, `/health`.
- Vision: opt-in Pixtral image input with `--mmproj FILE` (off by default; OpenAI `image_url` base64 data URIs). See [`docs/server.md`](docs/server.md).

## mad-chonk-qwen4

Qwen4-35B-A3B via `mad-chonk-qwen4`; inspect models with the `mad-chonk` CLI.

- Tested model: Swift Heretic GSQ-RCO `IQ3_XXS` (the benchmarked model). Other Qwen4-35B-A3B GGUFs are supported, including the `UD-IQ4_XS` layout; `UD-IQ4_XS` is the default filename lookup when `--model` is omitted. The second shard is read beside the first.
- Defaults: `--ctx 262144`, `--kv q8`, adaptive gated 3-draft MTP, model alias `amd-engine`; `--ctx` accepts multiples of 4096 from 16384 to 524288.
- Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/apply-template`, `/slots`, `/metrics`, `/health`, `/v1/messages`, and `/v1/messages/count_tokens` (Anthropic API).
- The model reasons before answering; `reasoning_content` counts toward `max_tokens`. `"chat_template_kwargs": {"enable_thinking": false}` skips reasoning (no-thinking sampling: temp 0.7 / top_p 0.8 / top_k 20 / presence 1.5 / min_p 0). See [`docs/server.md`](docs/server.md) for the full API.

## Requirements

- Linux with Mesa RADV
- Radeon RX 7900 XTX (gfx1100) with `VK_KHR_cooperative_matrix`
- Rust 1.99.1 (pinned in `rust-toolchain.toml`)
- `glslangValidator` (tested with 16.6; the build does not check the version)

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

- **Crimson** (Maggus407) — the base codebase and engine; its MIT notice is reproduced in
  [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md#crimson).
- **zubenelakrab/AMD-RX7900XT-Qwen4-Engine** (Pablo Andrés Aguilar Sepúlveda) — decode and prefill
  optimizations, DFlash2 drafter, wide-K kernels, WMMA prefill/restore, and
  `scripts/long_ctx_gate.py`.
- **RadixArk** — the Qwen4-35B-A3B DFlash2 drafter architecture and checkpoint, implemented here
  through the zubenelakrab fork.
- **MAD-Engine** (Den Ivanov / sxiii) — needle `tail`/`--triple`, multilingual workload,
  `chunked_prep`, and the mvd8 `(8,128)` wave64 retune.
- **jarojarojaro-jaro** — SC117 quant support, IQ kernels, draft shortlist, prefix cache, and
  related kernel work in this branch.
- **FoxesRCool1** — server/API/CLI features (PRs #4–#7) and 8,192-token routed-expert prefill
  batches (PR #17).
- **arjeousski** — prompt-cache reset fix (PR #3).
- **Caleb Ellis** — clippy fix and file splits.
- **Kernel** — MTP3/hybrid-router tweaks, n-gram table mapping, and `/metrics` gauges.
- **llama.cpp / ggml** — NemoChonk reference, quant formats, tokenizer, chat template, and
  benchmark source text.
- **Strata** (Niko1221 and contributors; AlligatorDan/Strata-7900XTX) — looped adapter math and
  kernels.
- **aiordanescu** — `qwen4-titus-loop` Strata branch and Talus fork, the source of the looped
  adapter math used here.
- **Titus** (`sliderforthewin`) — the Looped-Qwen4-35B-A3B adapter checkpoint.
- **scoria** (WeiZheng Huang), **hipfire** (warpfront), **PolyStrata** (SimplexAI), and **Citron**
  (kazuho) — design references.
- **Claude** (Anthropic), **DeepSeek**, and **Qwen** — AI co-authors of the engine work.

The code is MIT licensed; see [`LICENSE`](LICENSE) and
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) for third-party notices and license texts.
Model weights are not part of this repository and keep their own license.
