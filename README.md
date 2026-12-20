# mad-chonk

A Vulkan compute engine for local models on the Radeon RX 7900 XTX. It contains two
single-model engines derived from [Crimson](https://github.com/Maggus407/Crimson):

- **mad-nano** — NemoChonk (Mistral 5 Nano 95B-A7B) through `amd-engine-nano-server`.
- **mad-queen** — Qwen4-35B-A3B through `amd-engine-server` and the `amd-engine` CLI.

Both use a Rust host, hand-written GLSL compute kernels, and an OpenAI-compatible HTTP server.

## Speed

Measured on an RX 7900 XTX with greedy generation:

| Engine | Model | Context | Prefill (mad-chonk) | Prefill (llama.cpp) | Decode (mad-chonk) | Decode (llama.cpp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| mad-nano | NemoChonk-Nano-95B-A7B-Preview, UD-IQ2_XXS | 32768 | 2,910.5 tok/s | 717–756 tok/s | 170.5 tok/s | 62.7–66.4 tok/s |
| mad-queen | Qwen4-35B-A3B, UD-IQ4_XS | 131072 | 5,000–5,250 tok/s | about 2,200 tok/s | about 300 tok/s | 136–147 tok/s |

The llama.cpp references were measured on the same RX 7900 XTX: mad-nano against llama.cpp
master `76559a2ae` (HIP, `-ngl 99 -fa on -ncmoe 8`) for pp8192/tg256, and mad-queen against
llama.cpp's Vulkan build at 131072 context. Prompt lengths differ between the two engine rows,
so compare each engine primarily with its own llama.cpp column.

For mad-nano, the final same-session ABBA run improved prefill by 37.0% and decode by 16.2%
over the previous branch state, with identical output. Absolute rates vary a few percent with
desktop load and clocks.

## Requirements

Linux with Mesa RADV, a Radeon RX 7900 XTX (gfx1100) with `VK_KHR_cooperative_matrix`, Rust
1.99.1 (pinned in `rust-toolchain.toml`), and `glslangValidator` 16.6 or newer. Model weights
are not included in this repository.

```sh
cargo build --release
```

## mad-nano (NemoChonk)

Build and run the NemoChonk server:

```sh
cargo build --release -p nano-server

target/release/amd-engine-nano-server \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf \
  --ctx 32768 --host-expert-layers 9 --preload
```

The server listens on `127.0.0.1:8090` with default model alias `nano`. `--ctx` defaults to
65536 and `--host-expert-layers` to 10 (0 keeps all experts on the GPU). `--mtp` is accepted,
but MTP drafting is not wired into this server yet.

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

Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/detokenize`,
`/apply-template`, `/slots`, `/metrics`, `/health`.

The tested model is the [Unsloth NemoChonk
GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF). The engine accepts
that layout with `UD-IQ2_XXS` weights. Weights keep their own license; see
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).

## mad-queen (Qwen4)

Inspect a Qwen4 model without touching the GPU, then start the server:

```sh
cargo build --release -p server -p cli

export QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
target/release/amd-engine --model "$QWEN4_MODEL" info
target/release/amd-engine-server --model "$QWEN4_MODEL" --port 8090 --ctx 131072
```

The second shard is read from beside the first.

The Qwen4 path accepts Qwen4-35B-A3B GGUF models, including the `UD-IQ4_XS` layout and the
SC117 quant layouts (such as the Swift Heretic GSQ-RCO `IQ3_XXS` build). The server listens
on `127.0.0.1:8090` with default model alias `amd-engine`. `--ctx` defaults to 131072;
65536 and 262144 are also supported.

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "amd-engine",
    "messages": [{"role": "user", "content": "Write a haiku about VRAM."}],
    "max_tokens": 2000
  }'
```

Endpoints: `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/apply-template`, `/metrics`,
`/slots`, and `/v1/messages` (Anthropic API). The model reasons before answering:
`reasoning_content` counts toward `max_tokens`, and `"chat_template_kwargs":
{"enable_thinking": false}` skips reasoning. See [`docs/server.md`](docs/server.md) for the
full API.

## Security and testing

Both servers bind to `127.0.0.1` by default and have **no authentication**; keep them on
loopback or behind your own trusted proxy. They share prompt/KV caches within the process.
A GPU reset can close the desktop session, so save work before the first run.

`./check.sh` runs file-length checks, formatting, Clippy, and the workspace tests. Tests that
need the GPU or model files are skipped or `#[ignore]`d; run GPU tests one at a time with
`--test-threads=1`.

## Repository layout

- `crates/nano-server` — mad-nano HTTP server (`amd-engine-nano-server`).
- `crates/server`, `crates/cli` — mad-queen HTTP server (`amd-engine-server`) and model CLI
  (`amd-engine`).
- `crates/engine`, `crates/gpu`, `kernels/` — shared engine, Vulkan host layer, and GLSL
  kernels.
- `crates/model`, `crates/gguf`, `crates/quant`, `crates/tokenizer`, `crates/template`,
  `crates/reference`, `crates/vision` — model loading, quant formats, reference code, and
  supporting components.
- `docs/server.md` — server API guide. `bench/` — benchmark protocol and prompts.

## Credits

- **Crimson** (Maggus407) — the base codebase and engine.
- **zubenelakrab/AMD-RX7900XT-Qwen4-Engine** (Pablo Aguilar) — decode and prefill
  optimizations, DFlash2 drafter, wide-K kernels, WMMA prefill/restore, and
  `scripts/long_ctx_gate.py`.
- **MAD-Engine** (sxiii) — needle `tail`/`--triple`, multilingual workload, and
  `chunked_prep`.
- **jarojarojaro-jaro** — SC117 quant support, IQ kernels, draft shortlist, prefix cache, and
  related kernel work in this branch.
- **FoxesRCool1** — 8,192-token routed-expert prefill batches (PR #17).
- **Caleb Ellis** — clippy fix and file splits.
- **llama.cpp / ggml** — NemoChonk reference, quant formats, tokenizer, chat template, and
  benchmark source text.
- **Strata** (Niko1221; AlligatorDan/Strata-7900XTX) — looped adapter math and kernels.
- **scoria** and **hipfire** — design references.
- **DeepSeek** and **Qwen** — co-authors of the NemoChonk work.

The code is MIT licensed; see [`LICENSE`](LICENSE) and
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) for third-party notices and license texts.
Model weights are not part of this repository and keep their own license.
